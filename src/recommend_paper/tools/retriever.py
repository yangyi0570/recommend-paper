"""End-to-end paper retrieval pipeline.

This module connects the existing metadata/arXiv layer with PDF parsing,
chunking, LanceDB persistence, and final recall.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from openai import OpenAI
from pydantic import BaseModel, Field

from recommend_paper.tools.arxiv_util import download_arxiv_pdf
from recommend_paper.tools.chunk_summarizer import (
    DEFAULT_CHAT_MODEL,
    build_openai_summarizer_from_env,
)
from recommend_paper.tools.embedder import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OPENAI_BASE_URL,
    build_openai_embedder_from_env,
    normalize_openai_base_url,
)
from recommend_paper.tools.lancedb_util import (
    DEFAULT_DB_URI,
    DEFAULT_TABLE_NAME,
    save_chunks_to_lancedb,
    search_lancedb,
)
from recommend_paper.tools.paper_splitter import split_paper
from recommend_paper.tools.pdf_parser import parse_pdf


def _load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_arxiv_id(value: str) -> str:
    return value.replace("/", "_").replace(":", "_")


def _default_pdf_path(arxiv_id: str, pdf_dir: str) -> Path:
    return Path(pdf_dir) / f"{_safe_arxiv_id(arxiv_id)}.pdf"


def download_pdf_from_metadata(
    metadata: dict,
    pdf_dir: str = "./data/papers/pdf",
    force: bool = False,
) -> dict:
    """Download a PDF described by metadata unless it already exists."""

    arxiv_id = metadata.get("arxiv_id")
    if not arxiv_id:
        raise ValueError("metadata must contain arxiv_id")

    target = _default_pdf_path(arxiv_id, pdf_dir)
    if target.exists() and not force:
        return {
            "arxiv_id": arxiv_id,
            "pdf_url": metadata.get("pdf_url"),
            "local_path": str(target),
            "downloaded": False,
        }

    filename = target.name
    result = download_arxiv_pdf.invoke(
        {
            "arxiv_id": arxiv_id,
            "output_dir": pdf_dir,
            "filename": filename,
        }
    )
    result["downloaded"] = True
    return result


def index_paper_from_metadata(
    metadata: dict,
    pdf_dir: str = "./data/papers/pdf",
    parsed_dir: str = "./data/papers/parsed",
    chunks_dir: str = "./data/papers/chunks",
    db_uri: str = DEFAULT_DB_URI,
    table_name: str = DEFAULT_TABLE_NAME,
    chunk_size: int = 1800,
    chunk_overlap: int = 250,
    force_download: bool = False,
    use_openai: bool = True,
    summarize_chunks: bool = True,
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chat_model: str = DEFAULT_CHAT_MODEL,
    verbose: bool = False,
) -> dict:
    """Download, parse, chunk, and index one paper from metadata."""

    download = download_pdf_from_metadata(metadata, pdf_dir=pdf_dir, force=force_download)
    parsed = parse_pdf(
        pdf_path=download["local_path"],
        metadata=metadata,
        metadata_path=metadata.get("metadata_file"),
        output_dir=parsed_dir,
    )
    chunks = split_paper(parsed, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if verbose:
        print(f"split into {len(chunks)} chunks", flush=True)

    Path(chunks_dir).mkdir(parents=True, exist_ok=True)
    chunks_file = Path(chunks_dir) / f"{_safe_arxiv_id(parsed['arxiv_id'])}.json"
    with open(chunks_file, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    embedder = None
    summarizer = None
    if use_openai:
        embedder = build_openai_embedder_from_env(
            base_url=openai_base_url,
            model=embedding_model,
        )
        if summarize_chunks:
            summarizer = build_openai_summarizer_from_env(
                base_url=openai_base_url,
                model=chat_model,
            )

    save_result = save_chunks_to_lancedb(
        chunks,
        db_uri=db_uri,
        table_name=table_name,
        embedder=embedder,
        summarizer=summarizer,
        verbose=verbose,
    )

    return {
        "arxiv_id": parsed["arxiv_id"],
        "download": download,
        "parsed_file": parsed.get("parsed_file"),
        "chunks_file": str(chunks_file),
        "chunk_count": len(chunks),
        "lancedb": save_result,
        "use_openai": use_openai,
        "embedding_model": embedding_model if use_openai else None,
        "chat_model": chat_model if use_openai and summarize_chunks else None,
    }


def index_paper_from_metadata_file(
    metadata_path: str,
    pdf_dir: str = "./data/papers/pdf",
    parsed_dir: str = "./data/papers/parsed",
    chunks_dir: str = "./data/papers/chunks",
    db_uri: str = DEFAULT_DB_URI,
    table_name: str = DEFAULT_TABLE_NAME,
    chunk_size: int = 1800,
    chunk_overlap: int = 250,
    force_download: bool = False,
    use_openai: bool = True,
    summarize_chunks: bool = True,
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chat_model: str = DEFAULT_CHAT_MODEL,
    verbose: bool = False,
) -> dict:
    """Download, parse, chunk, and index one paper from a metadata JSON file."""

    metadata = _load_json(metadata_path)
    metadata.setdefault("metadata_file", metadata_path)
    return index_paper_from_metadata(
        metadata=metadata,
        pdf_dir=pdf_dir,
        parsed_dir=parsed_dir,
        chunks_dir=chunks_dir,
        db_uri=db_uri,
        table_name=table_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        force_download=force_download,
        use_openai=use_openai,
        summarize_chunks=summarize_chunks,
        openai_base_url=openai_base_url,
        embedding_model=embedding_model,
        chat_model=chat_model,
        verbose=verbose,
    )


def index_metadata_directory(
    metadata_dir: str,
    limit: Optional[int] = None,
    **kwargs,
) -> list[dict]:
    """Index all metadata JSON files from a directory."""

    files = sorted(Path(metadata_dir).glob("*.json"))
    if limit is not None:
        files = files[:limit]
    return [index_paper_from_metadata_file(str(path), **kwargs) for path in files]


def retrieve_papers(
    query: str,
    db_uri: str = DEFAULT_DB_URI,
    table_name: str = DEFAULT_TABLE_NAME,
    limit: int = 5,
    where: Optional[str] = None,
    use_openai: bool = True,
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> list[dict]:
    """Recall relevant paper chunks for a query."""

    embedder = None
    if use_openai:
        embedder = build_openai_embedder_from_env(
            base_url=openai_base_url,
            model=embedding_model,
        )

    return search_lancedb(
        query=query,
        db_uri=db_uri,
        table_name=table_name,
        limit=limit,
        where=where,
        embedder=embedder,
    )


def answer_with_retrieval(
    query: str,
    llm: BaseLanguageModel,
    db_uri: str = DEFAULT_DB_URI,
    table_name: str = DEFAULT_TABLE_NAME,
    limit: int = 5,
    use_openai: bool = True,
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict:
    """Retrieve chunks and ask an LLM to answer with citations."""

    chunks = retrieve_papers(
        query=query,
        db_uri=db_uri,
        table_name=table_name,
        limit=limit,
        use_openai=use_openai,
        openai_base_url=openai_base_url,
        embedding_model=embedding_model,
    )
    context = "\n\n".join(
        f"[{idx}] {item.get('title')} ({item.get('arxiv_id')}, p.{item.get('page_start')})\n{item.get('text')}"
        for idx, item in enumerate(chunks, start=1)
    )
    messages = [
        SystemMessage(
            content=(
                "You are a research assistant. Answer using only the retrieved "
                "paper chunks. Cite sources as [1], [2], etc. If context is "
                "insufficient, say what is missing."
            )
        ),
        HumanMessage(content=f"Question: {query}\n\nRetrieved context:\n{context}"),
    ]
    response = llm.invoke(messages)
    return {
        "query": query,
        "answer": response.content,
        "chunks": chunks,
    }


def answer_with_openai_retrieval(
    query: str,
    db_uri: str = DEFAULT_DB_URI,
    table_name: str = DEFAULT_TABLE_NAME,
    limit: int = 5,
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chat_model: str = DEFAULT_CHAT_MODEL,
) -> dict:
    """Retrieve chunks and answer with an OpenAI-compatible chat model."""

    chunks = retrieve_papers(
        query=query,
        db_uri=db_uri,
        table_name=table_name,
        limit=limit,
        use_openai=True,
        openai_base_url=openai_base_url,
        embedding_model=embedding_model,
    )
    context = "\n\n".join(
        f"[{idx}] {item.get('title')} ({item.get('arxiv_id')}, p.{item.get('page_start')})\n"
        f"Topic: {item.get('topic')}\n"
        f"Summary: {item.get('chunk_summary')}\n"
        f"Text: {item.get('text')}"
        for idx, item in enumerate(chunks, start=1)
    )
    client = OpenAI(
        base_url=normalize_openai_base_url(openai_base_url),
        api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
        timeout=180.0,
    )
    response = client.chat.completions.create(
        model=chat_model,
        temperature=0.2,
        max_tokens=1200,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a research assistant. Answer using only the retrieved "
                    "paper chunks. Cite sources as [1], [2], etc. If the context "
                    "is insufficient, say what is missing."
                ),
            },
            {"role": "user", "content": f"Question: {query}\n\nRetrieved context:\n{context}"},
        ],
    )
    return {
        "query": query,
        "answer": response.choices[0].message.content,
        "chunks": chunks,
    }


class IndexPaperInput(BaseModel):
    """Arguments for indexing one paper from metadata JSON."""

    metadata_path: str = Field(..., description="Path to a paper metadata JSON file.")
    pdf_dir: str = Field("./data/papers/pdf", description="PDF storage directory.")
    parsed_dir: str = Field("./data/papers/parsed", description="Parsed JSON directory.")
    chunks_dir: str = Field("./data/papers/chunks", description="Chunk JSON directory.")
    db_uri: str = Field(DEFAULT_DB_URI, description="Local LanceDB directory.")
    table_name: str = Field(DEFAULT_TABLE_NAME, description="LanceDB table name.")
    chunk_size: int = Field(1800, ge=200, le=8000, description="Target chunk size in characters.")
    chunk_overlap: int = Field(250, ge=0, le=2000, description="Chunk overlap in characters.")
    force_download: bool = Field(False, description="Download PDF even if a local file exists.")
    use_openai: bool = Field(True, description="Use OpenAI-compatible local models for embedding.")
    summarize_chunks: bool = Field(True, description="Use chat model to summarize each chunk before indexing.")
    openai_base_url: str = Field(DEFAULT_OPENAI_BASE_URL, description="OpenAI-compatible base URL.")
    embedding_model: str = Field(DEFAULT_EMBEDDING_MODEL, description="Embedding model name.")
    chat_model: str = Field(DEFAULT_CHAT_MODEL, description="Chat model name for chunk summaries.")
    verbose: bool = Field(False, description="Print indexing progress.")


class RetrieveInput(BaseModel):
    """Arguments for retrieving paper chunks."""

    query: str = Field(..., description="User query.")
    db_uri: str = Field(DEFAULT_DB_URI, description="Local LanceDB directory.")
    table_name: str = Field(DEFAULT_TABLE_NAME, description="LanceDB table name.")
    limit: int = Field(5, ge=1, le=50, description="Maximum chunks to return.")
    where: Optional[str] = Field(None, description="Optional LanceDB SQL filter.")
    use_openai: bool = Field(True, description="Use OpenAI-compatible embedding for the query.")
    openai_base_url: str = Field(DEFAULT_OPENAI_BASE_URL, description="OpenAI-compatible base URL.")
    embedding_model: str = Field(DEFAULT_EMBEDDING_MODEL, description="Embedding model name.")


@tool("index_paper_from_metadata", args_schema=IndexPaperInput)
def index_paper_from_metadata_tool(
    metadata_path: str,
    pdf_dir: str = "./data/papers/pdf",
    parsed_dir: str = "./data/papers/parsed",
    chunks_dir: str = "./data/papers/chunks",
    db_uri: str = DEFAULT_DB_URI,
    table_name: str = DEFAULT_TABLE_NAME,
    chunk_size: int = 1800,
    chunk_overlap: int = 250,
    force_download: bool = False,
    use_openai: bool = True,
    summarize_chunks: bool = True,
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chat_model: str = DEFAULT_CHAT_MODEL,
    verbose: bool = False,
) -> dict:
    """Download, parse, chunk, and index one paper from metadata JSON."""

    return index_paper_from_metadata_file(
        metadata_path=metadata_path,
        pdf_dir=pdf_dir,
        parsed_dir=parsed_dir,
        chunks_dir=chunks_dir,
        db_uri=db_uri,
        table_name=table_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        force_download=force_download,
        use_openai=use_openai,
        summarize_chunks=summarize_chunks,
        openai_base_url=openai_base_url,
        embedding_model=embedding_model,
        chat_model=chat_model,
        verbose=verbose,
    )


@tool("retrieve_paper_chunks", args_schema=RetrieveInput)
def retrieve_paper_chunks(
    query: str,
    db_uri: str = DEFAULT_DB_URI,
    table_name: str = DEFAULT_TABLE_NAME,
    limit: int = 5,
    where: Optional[str] = None,
    use_openai: bool = True,
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> list[dict]:
    """Recall relevant indexed paper chunks."""

    return retrieve_papers(
        query=query,
        db_uri=db_uri,
        table_name=table_name,
        limit=limit,
        where=where,
        use_openai=use_openai,
        openai_base_url=openai_base_url,
        embedding_model=embedding_model,
    )


RETRIEVER_TOOLS = [
    index_paper_from_metadata_tool,
    retrieve_paper_chunks,
]


IndexPaperInput.model_rebuild()
RetrieveInput.model_rebuild()
