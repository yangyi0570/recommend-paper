"""PDF parsing utilities for arXiv papers."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import fitz
import pdfplumber
from langchain_core.tools import tool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


def _load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(data: dict, path: str | Path) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return str(target)


def _safe_arxiv_id(value: str) -> str:
    return value.replace("/", "_").replace(":", "_")


def _clean_text(text: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines()]
    cleaned: list[str] = []
    blank_seen = False

    for line in lines:
        if not line:
            if cleaned and not blank_seen:
                cleaned.append("")
            blank_seen = True
            continue
        cleaned.append(line)
        blank_seen = False

    return "\n".join(cleaned).strip()


def _extract_pages_with_fitz(pdf_path: Path) -> tuple[dict, list[dict]]:
    doc = fitz.open(str(pdf_path))
    metadata = dict(doc.metadata or {})
    pages: list[dict] = []

    try:
        for page_index, page in enumerate(doc, start=1):
            text = page.get_text("text", sort=True)
            pages.append(
                {
                    "page_number": page_index,
                    "text": _clean_text(text),
                    "width": float(page.rect.width),
                    "height": float(page.rect.height),
                }
            )
    finally:
        doc.close()

    return metadata, pages


def _fill_missing_pages_with_pdfplumber(pdf_path: Path, pages: list[dict]) -> list[dict]:
    missing = {page["page_number"] for page in pages if not page.get("text")}
    if not missing:
        return pages

    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page_number in missing:
                if page_number - 1 >= len(pdf.pages):
                    continue
                text = pdf.pages[page_number - 1].extract_text() or ""
                pages[page_number - 1]["text"] = _clean_text(text)
    except Exception as exc:
        logger.warning("pdfplumber fallback failed for %s: %s", pdf_path, exc)

    return pages


def parse_pdf(
    pdf_path: str,
    metadata: Optional[dict] = None,
    metadata_path: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> dict:
    """Parse a paper PDF into page-level text and metadata.

    Args:
        pdf_path: Local PDF path.
        metadata: Optional arXiv metadata dict.
        metadata_path: Optional JSON metadata path. Used when ``metadata`` is
            not provided.
        output_dir: Optional directory to persist parsed JSON.

    Returns:
        JSON-serialisable parsed paper dict.
    """

    source_pdf = Path(pdf_path)
    if not source_pdf.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    paper_metadata = dict(metadata or {})
    if metadata_path and not paper_metadata:
        paper_metadata = _load_json(metadata_path)

    pdf_metadata, pages = _extract_pages_with_fitz(source_pdf)
    pages = _fill_missing_pages_with_pdfplumber(source_pdf, pages)

    arxiv_id = (
        paper_metadata.get("arxiv_id")
        or source_pdf.stem
    )
    title = paper_metadata.get("title") or pdf_metadata.get("title") or source_pdf.stem

    parsed = {
        "arxiv_id": arxiv_id,
        "title": title,
        "authors": paper_metadata.get("authors", []),
        "summary": paper_metadata.get("summary"),
        "categories": paper_metadata.get("categories", []),
        "published": paper_metadata.get("published"),
        "updated": paper_metadata.get("updated"),
        "pdf_url": paper_metadata.get("pdf_url"),
        "pdf_path": str(source_pdf),
        "metadata_file": metadata_path or paper_metadata.get("metadata_file"),
        "parser": "pymupdf",
        "parsed_at": datetime.now().isoformat(),
        "pdf_metadata": pdf_metadata,
        "page_count": len(pages),
        "pages": pages,
    }

    if output_dir:
        filename = f"{_safe_arxiv_id(arxiv_id)}.json"
        parsed["parsed_file"] = _write_json(parsed, Path(output_dir) / filename)

    return parsed


class ParsePdfInput(BaseModel):
    """Arguments for parsing a PDF file."""

    pdf_path: str = Field(..., description="Local path of the PDF to parse.")
    metadata_path: Optional[str] = Field(
        None, description="Optional JSON metadata path for the paper."
    )
    output_dir: Optional[str] = Field(
        "./data/papers/parsed",
        description="Directory where parsed JSON will be saved. Use null to skip saving.",
    )


@tool("parse_paper_pdf", args_schema=ParsePdfInput)
def parse_paper_pdf(
    pdf_path: str,
    metadata_path: Optional[str] = None,
    output_dir: Optional[str] = "./data/papers/parsed",
) -> dict:
    """Parse a local paper PDF and optionally save page-level JSON."""

    return parse_pdf(
        pdf_path=pdf_path,
        metadata_path=metadata_path,
        output_dir=output_dir,
    )


ParsePdfInput.model_rebuild()
