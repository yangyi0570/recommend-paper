"""LanceDB storage helpers for paper chunks."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, Optional

import lancedb
import pyarrow as pa
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from recommend_paper.tools.chunk_summarizer import ChunkSummarizer
from recommend_paper.tools.embedder import Embedder, get_default_embedder

logger = logging.getLogger(__name__)

DEFAULT_DB_URI = "./data/lancedb"
DEFAULT_TABLE_NAME = "paper_chunks"
DEFAULT_VECTOR_DIM = 384


def _load_chunks(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "chunks" in data:
        return data["chunks"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported chunks JSON format: {path}")


def _stringify_list(values: object) -> str:
    if values is None:
        return ""
    if isinstance(values, list):
        return ", ".join(str(value) for value in values)
    return str(values)


def _schema(vector_dim: int = DEFAULT_VECTOR_DIM) -> pa.Schema:
    return pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("arxiv_id", pa.string()),
            pa.field("chunk_index", pa.int32()),
            pa.field("title", pa.string()),
            pa.field("authors", pa.string()),
            pa.field("categories", pa.string()),
            pa.field("published", pa.string()),
            pa.field("updated", pa.string()),
            pa.field("pdf_url", pa.string()),
            pa.field("pdf_path", pa.string()),
            pa.field("metadata_file", pa.string()),
            pa.field("parsed_file", pa.string()),
            pa.field("page_start", pa.int32()),
            pa.field("page_end", pa.int32()),
            pa.field("text", pa.string()),
            pa.field("chunk_summary", pa.string()),
            pa.field("topic", pa.string()),
            pa.field("keywords", pa.string()),
            pa.field("embedding_text", pa.string()),
            pa.field("char_count", pa.int32()),
            pa.field("vector", pa.list_(pa.float32(), vector_dim)),
        ]
    )


def _embedding_text_from_chunk(chunk: dict) -> str:
    parts = [
        f"Title: {chunk.get('title') or ''}",
        f"Topic: {chunk.get('topic') or ''}",
        f"Summary: {chunk.get('chunk_summary') or ''}",
        f"Keywords: {_stringify_list(chunk.get('keywords'))}",
        f"Text: {(chunk.get('text') or '')[:1500]}",
    ]
    return "\n".join(part for part in parts if part.strip())


def _enrich_chunk(chunk: dict, summarizer: Optional[ChunkSummarizer] = None) -> dict:
    enriched = dict(chunk)
    if summarizer and not enriched.get("chunk_summary"):
        enriched.update(summarizer.summarize_chunk(enriched))

    if not enriched.get("chunk_summary"):
        text = " ".join((enriched.get("text") or "").split())
        enriched["chunk_summary"] = text[:700]
    if not enriched.get("topic"):
        enriched["topic"] = enriched.get("title") or ""
    if "keywords" not in enriched or enriched.get("keywords") is None:
        enriched["keywords"] = []

    enriched["embedding_text"] = enriched.get("embedding_text") or _embedding_text_from_chunk(enriched)
    return enriched


def _row_from_chunk(chunk: dict, vector: list[float]) -> dict:
    return {
        "id": str(chunk.get("id") or f"{chunk.get('arxiv_id', 'unknown')}:{chunk.get('chunk_index', 0)}"),
        "arxiv_id": str(chunk.get("arxiv_id") or ""),
        "chunk_index": int(chunk.get("chunk_index") or 0),
        "title": str(chunk.get("title") or ""),
        "authors": _stringify_list(chunk.get("authors")),
        "categories": _stringify_list(chunk.get("categories")),
        "published": str(chunk.get("published") or ""),
        "updated": str(chunk.get("updated") or ""),
        "pdf_url": str(chunk.get("pdf_url") or ""),
        "pdf_path": str(chunk.get("pdf_path") or ""),
        "metadata_file": str(chunk.get("metadata_file") or ""),
        "parsed_file": str(chunk.get("parsed_file") or ""),
        "page_start": int(chunk.get("page_start") or 0),
        "page_end": int(chunk.get("page_end") or chunk.get("page_start") or 0),
        "text": str(chunk.get("text") or ""),
        "chunk_summary": str(chunk.get("chunk_summary") or ""),
        "topic": str(chunk.get("topic") or ""),
        "keywords": _stringify_list(chunk.get("keywords")),
        "embedding_text": str(chunk.get("embedding_text") or ""),
        "char_count": int(chunk.get("char_count") or len(str(chunk.get("text") or ""))),
        "vector": [float(value) for value in vector],
    }


class LancePaperStore:
    """Small wrapper around a LanceDB table of paper chunks."""

    def __init__(
        self,
        db_uri: str = DEFAULT_DB_URI,
        table_name: str = DEFAULT_TABLE_NAME,
        embedder: Optional[Embedder] = None,
        summarizer: Optional[ChunkSummarizer] = None,
        vector_dim: int = DEFAULT_VECTOR_DIM,
        verbose: bool = False,
    ):
        self.db_uri = db_uri
        self.table_name = table_name
        self.embedder = embedder or get_default_embedder(vector_dim)
        self.summarizer = summarizer
        self.vector_dim = getattr(self.embedder, "dimension", vector_dim)
        self.verbose = verbose
        Path(db_uri).mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(db_uri)

    def get_or_create_table(self):
        if self.table_name in self.db.table_names():
            table = self.db.open_table(self.table_name)
            names = set(table.schema.names)
            required = {"chunk_summary", "topic", "keywords", "embedding_text", "vector"}
            missing = sorted(required - names)
            if missing:
                raise ValueError(
                    f"LanceDB table '{self.table_name}' is missing columns {missing}. "
                    "Use a new table name or recreate the table."
                )
            return table
        return self.db.create_table(self.table_name, schema=_schema(self.vector_dim), mode="create")

    def add_chunks(self, chunks: Iterable[dict]) -> dict:
        chunks = list(chunks)
        if not chunks:
            return {"db_uri": self.db_uri, "table_name": self.table_name, "added": 0}

        enriched_chunks = []
        for index, chunk in enumerate(chunks, start=1):
            if self.verbose and self.summarizer:
                print(f"summarizing chunk {index}/{len(chunks)}", flush=True)
            enriched_chunks.append(_enrich_chunk(chunk, self.summarizer))

        if self.verbose:
            print(f"embedding {len(enriched_chunks)} chunks", flush=True)
        texts = [chunk.get("embedding_text") or _embedding_text_from_chunk(chunk) for chunk in enriched_chunks]
        vectors = self.embedder.embed_documents(texts)
        if vectors:
            self.vector_dim = len(vectors[0])
        rows = [_row_from_chunk(chunk, vector) for chunk, vector in zip(enriched_chunks, vectors)]

        table = self.get_or_create_table()
        table.add(rows)
        return {
            "db_uri": self.db_uri,
            "table_name": self.table_name,
            "added": len(rows),
            "vector_dim": self.vector_dim,
        }

    def add_chunks_file(self, chunks_json_path: str) -> dict:
        return self.add_chunks(_load_chunks(chunks_json_path))

    def search(self, query: str, limit: int = 5, where: Optional[str] = None) -> list[dict]:
        table = self.get_or_create_table()
        vector = self.embedder.embed_query(query)
        builder = table.search(vector).limit(limit)
        if where:
            builder = builder.where(where)
        rows = builder.to_list()
        return [_result_row(row) for row in rows]


def _result_row(row: dict) -> dict:
    distance = row.get("_distance")
    return {
        "id": row.get("id"),
        "arxiv_id": row.get("arxiv_id"),
        "chunk_index": row.get("chunk_index"),
        "title": row.get("title"),
        "authors": row.get("authors"),
        "categories": row.get("categories"),
        "published": row.get("published"),
        "pdf_url": row.get("pdf_url"),
        "pdf_path": row.get("pdf_path"),
        "page_start": row.get("page_start"),
        "page_end": row.get("page_end"),
        "text": row.get("text"),
        "chunk_summary": row.get("chunk_summary"),
        "topic": row.get("topic"),
        "keywords": row.get("keywords"),
        "distance": float(distance) if distance is not None else None,
    }


def save_chunks_to_lancedb(
    chunks: Iterable[dict],
    db_uri: str = DEFAULT_DB_URI,
    table_name: str = DEFAULT_TABLE_NAME,
        embedder: Optional[Embedder] = None,
        summarizer: Optional[ChunkSummarizer] = None,
        verbose: bool = False,
) -> dict:
    """Embed and save paper chunks into LanceDB."""

    store = LancePaperStore(
        db_uri=db_uri,
        table_name=table_name,
        embedder=embedder,
        summarizer=summarizer,
        verbose=verbose,
    )
    return store.add_chunks(chunks)


def save_chunks_file_to_lancedb(
    chunks_json_path: str,
    db_uri: str = DEFAULT_DB_URI,
    table_name: str = DEFAULT_TABLE_NAME,
) -> dict:
    """Load chunk JSON and save it into LanceDB."""

    store = LancePaperStore(db_uri=db_uri, table_name=table_name)
    result = store.add_chunks_file(chunks_json_path)
    result["chunks_json_path"] = chunks_json_path
    return result


def search_lancedb(
    query: str,
    db_uri: str = DEFAULT_DB_URI,
    table_name: str = DEFAULT_TABLE_NAME,
    limit: int = 5,
    where: Optional[str] = None,
    embedder: Optional[Embedder] = None,
) -> list[dict]:
    """Search paper chunks in LanceDB."""

    store = LancePaperStore(db_uri=db_uri, table_name=table_name, embedder=embedder)
    return store.search(query=query, limit=limit, where=where)


class SaveChunksInput(BaseModel):
    """Arguments for saving chunks to LanceDB."""

    chunks_json_path: str = Field(..., description="Path to chunk JSON file.")
    db_uri: str = Field(DEFAULT_DB_URI, description="Local LanceDB directory.")
    table_name: str = Field(DEFAULT_TABLE_NAME, description="LanceDB table name.")


class SearchLanceInput(BaseModel):
    """Arguments for searching LanceDB chunks."""

    query: str = Field(..., description="User query.")
    db_uri: str = Field(DEFAULT_DB_URI, description="Local LanceDB directory.")
    table_name: str = Field(DEFAULT_TABLE_NAME, description="LanceDB table name.")
    limit: int = Field(5, ge=1, le=50, description="Maximum chunks to return.")
    where: Optional[str] = Field(None, description="Optional LanceDB SQL filter.")


@tool("save_paper_chunks_to_lancedb", args_schema=SaveChunksInput)
def save_paper_chunks_to_lancedb(
    chunks_json_path: str,
    db_uri: str = DEFAULT_DB_URI,
    table_name: str = DEFAULT_TABLE_NAME,
) -> dict:
    """Save paper chunk JSON into LanceDB."""

    return save_chunks_file_to_lancedb(
        chunks_json_path=chunks_json_path,
        db_uri=db_uri,
        table_name=table_name,
    )


@tool("search_paper_chunks", args_schema=SearchLanceInput)
def search_paper_chunks(
    query: str,
    db_uri: str = DEFAULT_DB_URI,
    table_name: str = DEFAULT_TABLE_NAME,
    limit: int = 5,
    where: Optional[str] = None,
) -> list[dict]:
    """Search indexed paper chunks from LanceDB."""

    return search_lancedb(
        query=query,
        db_uri=db_uri,
        table_name=table_name,
        limit=limit,
        where=where,
    )


SaveChunksInput.model_rebuild()
SearchLanceInput.model_rebuild()
