"""Tools for the recommend-paper system.

This package contains all tools used by workflow agents:
- arxiv_util: arXiv paper search and download tools
- storage: Paper metadata persistence
"""

from .arxiv_util import (
    ARXIV_TOOLS,
    search_arxiv_by_keyword,
    search_arxiv_by_id,
    download_arxiv_pdf,
    download_arxiv_source,
)
from .storage import PaperMetadataStore
from .pdf_parser import parse_pdf, parse_paper_pdf
from .paper_splitter import split_paper, split_parsed_paper
from .lancedb_util import (
    LancePaperStore,
    save_paper_chunks_to_lancedb,
    search_paper_chunks,
)
from .retriever import (
    RETRIEVER_TOOLS,
    answer_with_openai_retrieval,
    index_paper_from_metadata_tool,
    retrieve_paper_chunks,
)

# Tools specifically for search phase
SEARCH_TOOLS = [
    search_arxiv_by_keyword,
    search_arxiv_by_id,
]

INDEX_TOOLS = [
    parse_paper_pdf,
    split_parsed_paper,
    save_paper_chunks_to_lancedb,
]

__all__ = [
    "ARXIV_TOOLS",
    "SEARCH_TOOLS",
    "search_arxiv_by_keyword",
    "search_arxiv_by_id",
    "download_arxiv_pdf",
    "download_arxiv_source",
    "PaperMetadataStore",
    "parse_pdf",
    "parse_paper_pdf",
    "split_paper",
    "split_parsed_paper",
    "LancePaperStore",
    "save_paper_chunks_to_lancedb",
    "search_paper_chunks",
    "INDEX_TOOLS",
    "RETRIEVER_TOOLS",
    "answer_with_openai_retrieval",
    "index_paper_from_metadata_tool",
    "retrieve_paper_chunks",
]
