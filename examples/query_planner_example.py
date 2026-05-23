"""Example script demonstrating Query Planner Agent usage.

This script shows both batch mode and conversational mode for the query planner.
"""

import logging
import os
import sys

from dotenv import load_dotenv

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

# Load environment variables
load_dotenv()


def run_batch_mode():
    """Run query planner in batch mode with explicit parameters."""
    from langchain_qwq import ChatQwen
    from recommend_paper.workflows.query_planner import QueryPlannerAgent

    print("=" * 80)
    print("QUERY PLANNER - BATCH MODE")
    print("=" * 80)

    # Initialize LLM using Qwen (DashScope)
    if not os.getenv("DASHSCOPE_API_KEY"):
        raise ValueError(
            "DASHSCOPE_API_KEY environment variable not set. "
            "Please set it or run: export DASHSCOPE_API_KEY='your-key'"
        )
    
    llm = ChatQwen(
        model=os.getenv("LLM_MODEL", "deepseek-v4-flash"),
        max_tokens=3000,
        timeout=None,
        max_retries=2,
    )

    # Create agent
    agent = QueryPlannerAgent(
        llm=llm,
        storage_path="./data/papers/metadata",
    )

    # Run in batch mode
    result = agent.run_batch(
        keywords=["retrieval augmented generation", "long-term memory"],
        categories=["cs.IR", "cs.AI"],
        days=30,
        max_results=10,
    )

    # Print results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"\nFinal step: {result['current_step']}")
    print(f"Papers found: {len(result['search_results'])}")
    print(f"Papers saved: {len(result['saved_papers'])}")

    if result.get("error"):
        print(f"\n❌ Error: {result['error']}")

    if result["saved_papers"]:
        print("\n📄 Saved papers:")
        for i, paper in enumerate(result["saved_papers"][:5], 1):
            print(f"\n{i}. {paper['arxiv_id']}")
            print(f"   Title: {paper['title']}")
            print(f"   Authors: {', '.join(paper['authors'][:3])}")
            print(f"   Published: {paper['published']}")

    print("\n" + "=" * 80)


def run_conversational_mode():
    """Run query planner in conversational mode."""
    from langchain_qwq import ChatQwen
    from recommend_paper.workflows.query_planner import QueryPlannerAgent

    print("=" * 80)
    print("QUERY PLANNER - CONVERSATIONAL MODE")
    print("=" * 80)

    # Initialize LLM using Qwen (DashScope)
    if not os.getenv("DASHSCOPE_API_KEY"):
        raise ValueError(
            "DASHSCOPE_API_KEY environment variable not set. "
            "Please set it or run: export DASHSCOPE_API_KEY='your-key'"
        )
    
    llm = ChatQwen(
        model=os.getenv("LLM_MODEL", "deepseek-v4-flash"),
        max_tokens=3000,
        timeout=None,
        max_retries=2,
    )

    # Create agent
    agent = QueryPlannerAgent(
        llm=llm,
        storage_path="./data/papers/metadata",
    )

    # Start conversation
    initial_message = "I'm interested in recent papers about RAG and vector databases from the last 14 days"
    
    print(f"\n👤 User: {initial_message}\n")
    
    result = agent.run_conversational(
        initial_message=initial_message,
        max_turns=5,
    )

    # Print conversation
    print("\n" + "=" * 80)
    print("CONVERSATION")
    print("=" * 80)
    for msg in result.get("messages", []):
        role = "🤖 Agent" if hasattr(msg, "content") else "👤 User"
        print(f"\n{role}: {msg.content}")

    # Print results summary
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"\nFinal step: {result['current_step']}")
    print(f"Papers found: {len(result['search_results'])}")
    print(f"Papers saved: {len(result['saved_papers'])}")

    if result.get("error"):
        print(f"\n❌ Error: {result['error']}")

    print("\n" + "=" * 80)


def check_storage_stats():
    """Check metadata storage statistics."""
    from recommend_paper.tools.storage import PaperMetadataStore

    print("=" * 80)
    print("METADATA STORAGE STATISTICS")
    print("=" * 80)

    store = PaperMetadataStore("./data/papers/metadata")
    stats = store.get_stats()

    print(f"\n📊 Storage path: {stats['storage_path']}")
    print(f"📄 Total papers: {stats['total_papers']}")
    print(f"💾 Storage size: {stats['storage_size_mb']:.2f} MB")

    # List recent papers
    papers = store.list_papers()
    if papers:
        print(f"\n📋 Recent papers (last 5):")
        for paper in papers[:5]:
            print(f"\n  - {paper['arxiv_id']}")
            print(f"    Title: {paper['title'][:80]}...")
            print(f"    Stored: {paper['stored_at']}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        mode = sys.argv[1]
    else:
        mode = "batch"

    if mode == "batch":
        run_batch_mode()
    elif mode == "conversational":
        run_conversational_mode()
    elif mode == "stats":
        check_storage_stats()
    else:
        print("Usage: python examples/query_planner_example.py [batch|conversational|stats]")
        sys.exit(1)
