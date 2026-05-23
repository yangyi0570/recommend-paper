"""Query Planner Agent implementation.

Implements the main agent that orchestrates the query planning workflow:
- Conversational parameter collection
- arXiv search execution
- Metadata persistence
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.language_models import BaseLanguageModel
from langgraph.graph import END, StateGraph

from recommend_paper.tools.arxiv_search import search_arxiv_by_keyword
from recommend_paper.tools.storage import PaperMetadataStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------


class QueryPlannerState(TypedDict):
    """State for the query planner workflow."""

    # User interaction
    messages: list
    user_keywords: List[str]
    user_categories: List[str]
    days_back: int
    max_results: int
    
    # Search results
    query_string: str
    search_results: List[dict]
    
    # Storage
    saved_papers: List[dict]
    storage_path: str
    
    # Control
    current_step: str
    error: Optional[str]


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------


class QueryPlannerAgent:
    """Agent that plans queries, searches arXiv, and saves metadata."""

    SYSTEM_PROMPT = """You are a research paper discovery assistant. Your job is to:

1. Help users find relevant papers on arXiv by understanding their research interests
2. Collect search parameters through conversation:
   - Keywords/topics they care about
   - arXiv categories (e.g., cs.AI, cs.IR, cs.LG)
   - Time window (how many days back to search)
   - Maximum number of results
3. Execute the search and save results locally

Be conversational and helpful. Ask clarifying questions when needed.
If the user provides all parameters at once, confirm and proceed directly.

Common arXiv categories:
- cs.AI: Artificial Intelligence
- cs.LG: Machine Learning  
- cs.IR: Information Retrieval
- cs.CL: Computation and Language (NLP)
- cs.CV: Computer Vision
- cs.SE: Software Engineering

When you have all needed parameters, output a JSON with:
```json
{
  "keywords": ["keyword1", "keyword2"],
  "categories": ["cs.AI", "cs.LG"],
  "days": 30,
  "max_results": 20
}
```
"""

    def __init__(
        self,
        llm: BaseLanguageModel,
        storage_path: str = "./data/papers/metadata",
    ):
        """Initialize the Query Planner Agent.
        
        Args:
            llm: Language model for conversation and query planning
            storage_path: Path to save paper metadata JSON files
        """
        self.llm = llm
        self.storage = PaperMetadataStore(storage_path)
        self.graph = self._build_graph()

    def _build_graph(self):
        """Build the LangGraph workflow."""
        workflow = StateGraph(QueryPlannerState)

        # Add nodes
        workflow.add_node("collect_params", self._collect_parameters)
        workflow.add_node("execute_search", self._execute_search)
        workflow.add_node("save_metadata", self._save_metadata)

        # Define edges
        workflow.set_entry_point("collect_params")
        workflow.add_edge("collect_params", "execute_search")
        workflow.add_edge("execute_search", "save_metadata")
        workflow.add_edge("save_metadata", END)

        return workflow.compile()

    def _collect_parameters(self, state: QueryPlannerState) -> dict:
        """Collect search parameters through conversation."""
        messages = state.get("messages", [])
        
        # If we already have parameters from user input, skip conversation
        if state.get("user_keywords") or state.get("user_categories"):
            keywords = state.get("user_keywords", [])
            categories = state.get("user_categories", [])
            days = state.get("days_back", 30)
            max_results = state.get("max_results", 20)
            
            # Build query string
            query_parts = []
            if categories:
                cat_query = " OR ".join([f"cat:{cat}" for cat in categories])
                query_parts.append(f"({cat_query})")
            
            if keywords:
                kw_query = " OR ".join([f'(ti:"{kw}" OR abs:"{kw}")' for kw in keywords])
                query_parts.append(f"({kw_query})")
            
            query_string = " AND ".join(query_parts) if query_parts else " ".join(keywords)
            
            return {
                "query_string": query_string,
                "current_step": "params_collected",
                "messages": messages + [
                    AIMessage(content=f"✅ Search parameters collected:\n"
                                     f"- Keywords: {', '.join(keywords) if keywords else 'None'}\n"
                                     f"- Categories: {', '.join(categories) if categories else 'None'}\n"
                                     f"- Time window: {days} days\n"
                                     f"- Max results: {max_results}\n\n"
                                     f"Query: {query_string}")
                ]
            }

        # Otherwise, use LLM to have a conversation
        system_msg = SystemMessage(content=self.SYSTEM_PROMPT)
        conversation = [system_msg] + messages
        
        response = self.llm.invoke(conversation)
        
        # Try to parse JSON from response
        try:
            content = response.content
            # Extract JSON from code block if present
            if "```json" in content:
                json_str = content.split("```json")[1].split("```")[0].strip()
            else:
                json_str = content
            
            params = json.loads(json_str)
            
            keywords = params.get("keywords", [])
            categories = params.get("categories", [])
            days = params.get("days", 30)
            max_results = params.get("max_results", 20)
            
            # Build query string
            query_parts = []
            if categories:
                cat_query = " OR ".join([f"cat:{cat}" for cat in categories])
                query_parts.append(f"({cat_query})")
            
            if keywords:
                kw_query = " OR ".join([f'(ti:"{kw}" OR abs:"{kw}")' for kw in keywords])
                query_parts.append(f"({kw_query})")
            
            query_string = " AND ".join(query_parts) if query_parts else " ".join(keywords)
            
            return {
                "user_keywords": keywords,
                "user_categories": categories,
                "days_back": days,
                "max_results": max_results,
                "query_string": query_string,
                "current_step": "params_collected",
                "messages": messages + [response]
            }
            
        except (json.JSONDecodeError, KeyError) as e:
            # If parsing fails, continue conversation
            logger.warning(f"Failed to parse LLM response as JSON: {e}")
            return {
                "current_step": "collecting_params",
                "messages": messages + [response]
            }

    def _execute_search(self, state: QueryPlannerState) -> dict:
        """Execute arXiv search using collected parameters."""
        query_string = state.get("query_string", "")
        max_results = state.get("max_results", 20)
        
        if not query_string:
            return {
                "error": "No query string available",
                "current_step": "search_failed",
                "search_results": []
            }

        try:
            logger.info(f"Executing search: query='{query_string}', max_results={max_results}")
            
            # Call the arXiv search tool
            results = search_arxiv_by_keyword.invoke({
                "query": query_string,
                "max_results": max_results,
                "sort_by": "submittedDate",
                "sort_order": "descending"
            })
            
            logger.info(f"Found {len(results)} papers")
            
            return {
                "search_results": results,
                "current_step": "search_completed",
                "messages": state.get("messages", []) + [
                    AIMessage(content=f"🔍 Search completed! Found {len(results)} papers.")
                ]
            }
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return {
                "error": str(e),
                "current_step": "search_failed",
                "search_results": [],
                "messages": state.get("messages", []) + [
                    AIMessage(content=f"❌ Search failed: {str(e)}")
                ]
            }

    def _save_metadata(self, state: QueryPlannerState) -> dict:
        """Save paper metadata to local storage."""
        papers = state.get("search_results", [])
        
        if not papers:
            return {
                "current_step": "save_completed",
                "saved_papers": [],
                "messages": state.get("messages", []) + [
                    AIMessage(content="ℹ️  No papers to save.")
                ]
            }

        try:
            saved = self.storage.save_batch(papers)
            
            summary = (
                f"💾 Metadata saved!\n"
                f"- Saved: {len(saved)} papers\n"
                f"- Location: {self.storage.storage_path}\n\n"
                f"Paper IDs:\n" + 
                "\n".join([f"  - {p['arxiv_id']}: {p['title'][:60]}..." for p in saved[:5]])
            )
            
            return {
                "saved_papers": saved,
                "current_step": "save_completed",
                "messages": state.get("messages", []) + [
                    AIMessage(content=summary)
                ]
            }
            
        except Exception as e:
            logger.error(f"Failed to save metadata: {e}")
            return {
                "error": str(e),
                "current_step": "save_failed",
                "saved_papers": [],
                "messages": state.get("messages", []) + [
                    AIMessage(content=f"❌ Failed to save metadata: {str(e)}")
                ]
            }

    def run_conversational(
        self,
        initial_message: str,
        max_turns: int = 5,
    ) -> dict:
        """Run the agent in conversational mode.
        
        Args:
            initial_message: User's first message
            max_turns: Maximum conversation turns
            
        Returns:
            Final state with search results
        """
        state = {
            "messages": [HumanMessage(content=initial_message)],
            "user_keywords": [],
            "user_categories": [],
            "days_back": 30,
            "max_results": 20,
            "query_string": "",
            "search_results": [],
            "saved_papers": [],
            "storage_path": self.storage.storage_path,
            "current_step": "start",
            "error": None,
        }

        # Run the graph
        final_state = self.graph.invoke(state)
        
        return final_state

    def run_batch(
        self,
        keywords: List[str],
        categories: Optional[List[str]] = None,
        days: int = 30,
        max_results: int = 20,
    ) -> dict:
        """Run the agent in batch mode with explicit parameters.
        
        Args:
            keywords: Search keywords
            categories: arXiv categories to filter
            days: Days back to search
            max_results: Maximum number of results
            
        Returns:
            Final state with search results
        """
        state = {
            "messages": [],
            "user_keywords": keywords,
            "user_categories": categories or [],
            "days_back": days,
            "max_results": max_results,
            "query_string": "",
            "search_results": [],
            "saved_papers": [],
            "storage_path": self.storage.storage_path,
            "current_step": "start",
            "error": None,
        }

        # Run the graph
        final_state = self.graph.invoke(state)
        
        return final_state
