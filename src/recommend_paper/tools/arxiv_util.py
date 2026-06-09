"""arXiv LangChain tools.

This module wraps the `arxiv` Python client into a set of LangChain tools so
they can be plugged into an agent / tool-calling LLM. The original ad-hoc
script has been split into discrete, side-effect-free (where possible) tools:

- ``search_arxiv_by_keyword``: search recent papers by free-text query.
- ``search_arxiv_by_id``: fetch metadata for a list of arXiv IDs.
- ``download_arxiv_pdf``: download the PDF of a paper to a local path.
- ``download_arxiv_source``: download the source tarball of a paper.

All tools return JSON-serialisable Python structures so the LLM can read them
back easily.
"""

from __future__ import annotations

import os
from typing import List, Literal, Optional
from urllib.request import urlretrieve

import arxiv
from langchain_core.tools import tool
from pydantic import BaseModel, Field

# A single shared client. ``arxiv.Client`` is cheap to construct but reusing it
# keeps connection pooling and rate-limit state consistent across tool calls.
_client = arxiv.Client()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_SORT_BY_MAP = {
    "relevance": arxiv.SortCriterion.Relevance,
    "lastUpdatedDate": arxiv.SortCriterion.LastUpdatedDate,
    "submittedDate": arxiv.SortCriterion.SubmittedDate,
}

_SORT_ORDER_MAP = {
    "ascending": arxiv.SortOrder.Ascending,
    "descending": arxiv.SortOrder.Descending,
}


def _result_to_dict(r: arxiv.Result) -> dict:
    """Convert an ``arxiv.Result`` into a JSON-friendly dict."""
    return {
        "entry_id": r.entry_id,
        "arxiv_id": r.get_short_id(),
        "title": r.title,
        "summary": r.summary,
        "authors": [a.name for a in r.authors],
        "categories": list(r.categories),
        "primary_category": r.primary_category,
        "published": r.published.isoformat() if r.published else None,
        "updated": r.updated.isoformat() if r.updated else None,
        "pdf_url": r.pdf_url,
        "comment": r.comment,
        "journal_ref": r.journal_ref,
        "doi": r.doi,
    }


# ---------------------------------------------------------------------------
# Tool input schemas
# ---------------------------------------------------------------------------


class SearchByKeywordInput(BaseModel):
    """Arguments for searching arXiv by a free-text query."""

    query: str = Field(
        ...,
        description=(
            "arXiv query string. Syntax: field:value. Fields: ti(title), au(author), abs(abstract), cat(category), all(all). "
            "Rules: use explicit fields, quote multi-word phrases, use AND/OR/ANDNOT, parenthesize mixed logic, prefer category filtering. "
            "Preferred: (cat:<domain>) AND (ti:<topic> OR abs:<topic>)"
        ),
    )
    max_results: int = Field(
        10, ge=1, le=200, description="Maximum number of papers to return (1-200)."
    )
    sort_by: Literal["relevance", "lastUpdatedDate", "submittedDate"] = Field(
        "submittedDate", description="Sort criterion for the results."
    )
    sort_order: Literal["ascending", "descending"] = Field(
        "descending", description="Sort order."
    )


class SearchByIdInput(BaseModel):
    """Arguments for fetching arXiv papers by ID."""

    id_list: List[str] = Field(
        ...,
        description="List of arXiv IDs, e.g. ['1605.08386v1', '2305.12345'].",
        min_length=1,
    )


class DownloadPdfInput(BaseModel):
    """Arguments for downloading the PDF of an arXiv paper."""

    arxiv_id: str = Field(
        ..., description="arXiv ID of the paper to download, e.g. '1605.08386v1'."
    )
    output_dir: str = Field(
        "./data/papers/pdf",
        description="Directory where the PDF will be saved. Created if missing.",
    )
    filename: Optional[str] = Field(
        None,
        description=(
            "Optional file name (without directory). Defaults to '<arxiv_id>.pdf'."
        ),
    )


class DownloadSourceInput(BaseModel):
    """Arguments for downloading the source tarball of an arXiv paper."""

    arxiv_id: str = Field(..., description="arXiv ID of the paper.")
    output_dir: str = Field(
        "./data/papers/source",
        description="Directory where the tarball will be saved. Created if missing.",
    )
    filename: Optional[str] = Field(
        None,
        description="Optional file name. Defaults to '<arxiv_id>.tar.gz'.",
    )


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool("search_arxiv_by_keyword", args_schema=SearchByKeywordInput)
def search_arxiv_by_keyword(
    query: str,
    max_results: int = 10,
    sort_by: str = "submittedDate",
    sort_order: str = "descending",
) -> List[dict]:
    """Search arXiv papers by a free-text query and return their metadata.

    Use this when the user gives keywords, an author name, a title fragment,
    or a topic to explore. Returns a list of paper metadata dicts.
    """
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=_SORT_BY_MAP[sort_by],
        sort_order=_SORT_ORDER_MAP[sort_order],
    )
    return [_result_to_dict(r) for r in _client.results(search)]


@tool("search_arxiv_by_id", args_schema=SearchByIdInput)
def search_arxiv_by_id(id_list: List[str]) -> List[dict]:
    """Fetch arXiv papers by their IDs and return their metadata.

    Use this when the user already knows the arXiv ID(s) of the paper(s).
    """
    search = arxiv.Search(id_list=id_list)
    return [_result_to_dict(r) for r in _client.results(search)]


@tool("download_arxiv_pdf", args_schema=DownloadPdfInput)
def download_arxiv_pdf(
    arxiv_id: str,
    output_dir: str = "./data/papers/pdf",
    filename: Optional[str] = None,
) -> dict:
    """Download the PDF of an arXiv paper to a local file.

    Returns a dict with the local path, the PDF URL and the arXiv ID.
    """
    search = arxiv.Search(id_list=[arxiv_id])
    paper = next(_client.results(search))

    os.makedirs(output_dir, exist_ok=True)
    filename = filename or f"{paper.get_short_id()}.pdf"
    target_path = os.path.join(output_dir, filename)

    urlretrieve(paper.pdf_url, target_path)
    return {
        "arxiv_id": paper.get_short_id(),
        "pdf_url": paper.pdf_url,
        "local_path": target_path,
    }


@tool("download_arxiv_source", args_schema=DownloadSourceInput)
def download_arxiv_source(
    arxiv_id: str,
    output_dir: str = "./data/papers/source",
    filename: Optional[str] = None,
) -> dict:
    """Download the LaTeX source tarball of an arXiv paper to a local file.

    Returns a dict with the local path, the source URL and the arXiv ID.
    """
    search = arxiv.Search(id_list=[arxiv_id])
    paper = next(_client.results(search))

    os.makedirs(output_dir, exist_ok=True)
    filename = filename or f"{paper.get_short_id()}.tar.gz"
    target_path = os.path.join(output_dir, filename)

    source_url = paper.source_url() if callable(getattr(paper, "source_url", None)) else paper.pdf_url.replace("/pdf/", "/src/")
    urlretrieve(source_url, target_path)
    return {
        "arxiv_id": paper.get_short_id(),
        "source_url": source_url,
        "local_path": target_path,
    }


# Convenient export so callers can do ``from arxiv.client import ARXIV_TOOLS``
# and bind the whole set to an LLM in one line.
ARXIV_TOOLS = [
    search_arxiv_by_keyword,
    search_arxiv_by_id,
    download_arxiv_pdf,
    download_arxiv_source,
]

# Rebuild Pydantic models to ensure Literal types are properly registered
SearchByKeywordInput.model_rebuild()
SearchByIdInput.model_rebuild()
DownloadPdfInput.model_rebuild()
DownloadSourceInput.model_rebuild()


if __name__ == "__main__":
    # Quick smoke test when running the file directly.
    print(search_arxiv_by_keyword.invoke({"query": "quantum", "max_results": 2}))
    print(search_arxiv_by_id.invoke({"id_list": ["1605.08386v1"]}))
