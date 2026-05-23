"""Tools for the recommend-paper system.

This package contains all tools used by workflow agents:
- arxiv_search: arXiv paper search and download tools
- storage: Paper metadata persistence
"""

from .arxiv_search import (
    ARXIV_TOOLS,
    search_arxiv_by_keyword,
    search_arxiv_by_id,
    download_arxiv_pdf,
    download_arxiv_source,
)
from .storage import PaperMetadataStore

# Tools specifically for search phase
SEARCH_TOOLS = [
    search_arxiv_by_keyword,
    search_arxiv_by_id,
]

__all__ = [
    "ARXIV_TOOLS",
    "SEARCH_TOOLS",
    "search_arxiv_by_keyword",
    "search_arxiv_by_id",
    "download_arxiv_pdf",
    "download_arxiv_source",
    "PaperMetadataStore",
]
