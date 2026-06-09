"""Split parsed papers into retrievable chunks."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field


def _load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(data: list[dict], path: str | Path) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return str(target)


def _safe_arxiv_id(value: str) -> str:
    return value.replace("/", "_").replace(":", "_")


def _window_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        hard_end = min(start + chunk_size, len(text))
        end = hard_end

        if hard_end < len(text):
            split_at = max(
                text.rfind("\n\n", start, hard_end),
                text.rfind(". ", start, hard_end),
                text.rfind("。", start, hard_end),
                text.rfind("\n", start, hard_end),
                text.rfind(" ", start, hard_end),
            )
            if split_at > start + chunk_size // 2:
                end = split_at + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break
        start = max(end - chunk_overlap, 0)

    return chunks


def split_paper(
    parsed_paper: dict,
    chunk_size: int = 1800,
    chunk_overlap: int = 250,
    min_chunk_chars: int = 120,
) -> list[dict]:
    """Split a parsed paper dict into page-aware chunks."""

    arxiv_id = parsed_paper.get("arxiv_id") or "unknown"
    pages = parsed_paper.get("pages", [])
    chunks: list[dict] = []

    for page in pages:
        page_number = int(page.get("page_number", len(chunks) + 1))
        page_text = page.get("text") or ""

        for text in _window_text(page_text, chunk_size, chunk_overlap):
            if len(text) < min_chunk_chars and chunks:
                previous = chunks[-1]
                if previous["page_end"] == page_number:
                    previous["text"] = f"{previous['text']}\n\n{text}".strip()
                    previous["char_count"] = len(previous["text"])
                    continue

            chunk_index = len(chunks)
            chunks.append(
                {
                    "id": f"{_safe_arxiv_id(arxiv_id)}:{chunk_index:05d}",
                    "arxiv_id": arxiv_id,
                    "chunk_index": chunk_index,
                    "title": parsed_paper.get("title"),
                    "authors": parsed_paper.get("authors", []),
                    "summary": parsed_paper.get("summary"),
                    "categories": parsed_paper.get("categories", []),
                    "published": parsed_paper.get("published"),
                    "updated": parsed_paper.get("updated"),
                    "pdf_url": parsed_paper.get("pdf_url"),
                    "pdf_path": parsed_paper.get("pdf_path"),
                    "metadata_file": parsed_paper.get("metadata_file"),
                    "parsed_file": parsed_paper.get("parsed_file"),
                    "page_start": page_number,
                    "page_end": page_number,
                    "text": text,
                    "char_count": len(text),
                    "created_at": datetime.now().isoformat(),
                }
            )

    return chunks


def split_parsed_paper_file(
    parsed_json_path: str,
    output_dir: Optional[str] = "./data/papers/chunks",
    chunk_size: int = 1800,
    chunk_overlap: int = 250,
    min_chunk_chars: int = 120,
) -> dict:
    """Load parsed paper JSON, split it, and optionally save chunks."""

    parsed = _load_json(parsed_json_path)
    chunks = split_paper(
        parsed,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_chars=min_chunk_chars,
    )

    result = {
        "arxiv_id": parsed.get("arxiv_id"),
        "chunk_count": len(chunks),
        "chunks": chunks,
    }

    if output_dir:
        filename = f"{_safe_arxiv_id(result['arxiv_id'] or Path(parsed_json_path).stem)}.json"
        result["chunks_file"] = _write_json(chunks, Path(output_dir) / filename)

    return result


class SplitPaperInput(BaseModel):
    """Arguments for splitting parsed paper JSON."""

    parsed_json_path: str = Field(..., description="Path to parsed paper JSON.")
    output_dir: Optional[str] = Field(
        "./data/papers/chunks",
        description="Directory where chunk JSON will be saved. Use null to skip saving.",
    )
    chunk_size: int = Field(1800, ge=200, le=8000, description="Target chunk size in characters.")
    chunk_overlap: int = Field(250, ge=0, le=2000, description="Character overlap between chunks.")
    min_chunk_chars: int = Field(120, ge=0, le=1000, description="Minimum chunk size.")


@tool("split_parsed_paper", args_schema=SplitPaperInput)
def split_parsed_paper(
    parsed_json_path: str,
    output_dir: Optional[str] = "./data/papers/chunks",
    chunk_size: int = 1800,
    chunk_overlap: int = 250,
    min_chunk_chars: int = 120,
) -> dict:
    """Split parsed paper JSON into retrievable chunks."""

    return split_parsed_paper_file(
        parsed_json_path=parsed_json_path,
        output_dir=output_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_chars=min_chunk_chars,
    )


SplitPaperInput.model_rebuild()
