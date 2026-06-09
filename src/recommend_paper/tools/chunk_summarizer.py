"""Chunk enrichment with OpenAI-compatible chat models."""

from __future__ import annotations

import json
import os
import re
from typing import Optional, Protocol

from openai import OpenAI

from recommend_paper.tools.embedder import normalize_openai_base_url


DEFAULT_CHAT_MODEL = "qwen/qwen3.5-9b"
DEFAULT_OPENAI_BASE_URL = "http://127.0.0.1:1234/v1"


class ChunkSummarizer(Protocol):
    """Minimal interface used by LanceDB indexing."""

    def summarize_chunk(self, chunk: dict) -> dict:
        """Return enrichment fields for one chunk."""


def _extract_json(content: str) -> dict:
    content = (content or "").strip()
    if not content:
        return {}

    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?", "", content, flags=re.IGNORECASE).strip()
        content = re.sub(r"```$", "", content).strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}


def _fallback_summary(chunk: dict, max_chars: int = 700) -> dict:
    text = " ".join((chunk.get("text") or "").split())
    return {
        "chunk_summary": text[:max_chars],
        "topic": chunk.get("title") or "unknown",
        "keywords": [],
    }


class OpenAIChunkSummarizer:
    """Summarize chunks with an OpenAI-compatible chat API."""

    def __init__(
        self,
        model: str = DEFAULT_CHAT_MODEL,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        api_key: str = "not-needed",
        temperature: float = 0.1,
        max_tokens: int = 1200,
        timeout: float = 180.0,
    ):
        self.model = model
        self.base_url = normalize_openai_base_url(base_url)
        self.api_key = api_key or "not-needed"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=timeout,
        )

    def summarize_chunk(self, chunk: dict) -> dict:
        """Generate ``chunk_summary``, ``topic``, and ``keywords`` for a chunk."""

        title = chunk.get("title") or ""
        page = chunk.get("page_start") or ""
        text = (chunk.get("text") or "").strip()
        prompt = (
            "/no_think\n"
            "Summarize this academic paper chunk for retrieval indexing.\n"
            "Return JSON only with these keys:\n"
            "- chunk_summary: 2-4 concise sentences preserving technical claims.\n"
            "- topic: a short noun phrase, at most 10 words.\n"
            "- keywords: 3-8 important technical keywords.\n\n"
            f"Paper title: {title}\n"
            f"Page: {page}\n"
            f"Chunk text:\n{text[:7000]}"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a careful research paper indexing assistant. "
                            "Do not show reasoning. Return valid JSON only. /no_think"
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            message = response.choices[0].message
            content = message.content or getattr(message, "reasoning_content", "") or ""
            data = _extract_json(content)
            if not data:
                data = _fallback_summary(chunk)
        except Exception:
            data = _fallback_summary(chunk)

        summary = str(data.get("chunk_summary") or "").strip()
        topic = str(data.get("topic") or "").strip()
        keywords = data.get("keywords") or []
        if isinstance(keywords, str):
            keywords = [item.strip() for item in keywords.split(",") if item.strip()]
        if not isinstance(keywords, list):
            keywords = []

        fallback = _fallback_summary(chunk)
        return {
            "chunk_summary": summary or fallback["chunk_summary"],
            "topic": topic or fallback["topic"],
            "keywords": [str(item) for item in keywords],
        }


def build_openai_summarizer_from_env(
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> OpenAIChunkSummarizer:
    """Build a local OpenAI-compatible chunk summarizer."""

    return OpenAIChunkSummarizer(
        base_url=base_url or os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        model=model or os.getenv("CHAT_MODEL", DEFAULT_CHAT_MODEL),
        api_key=api_key or os.getenv("OPENAI_API_KEY", "not-needed"),
        temperature=float(os.getenv("CHAT_TEMPERATURE", "0.1")),
        max_tokens=int(os.getenv("CHAT_MAX_TOKENS", "1200")),
    )
