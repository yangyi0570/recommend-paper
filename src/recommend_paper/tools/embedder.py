"""Embedding helpers for paper retrieval.

The project supports both a deterministic offline hashing embedder and an
OpenAI-compatible embedding endpoint. The OpenAI-compatible path is intended
for local servers such as LM Studio, vLLM, Ollama's OpenAI API, or any service
exposing ``/v1/embeddings``.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Iterable, List, Optional, Protocol

from openai import OpenAI


DEFAULT_OPENAI_BASE_URL = "http://127.0.0.1:1234/v1"
DEFAULT_EMBEDDING_MODEL = "text-embedding-bge-m3"
DEFAULT_EMBEDDING_DIM = 1024


class Embedder(Protocol):
    """Minimal embedding interface used by LanceDB utilities."""

    dimension: int

    def embed_documents(self, texts: Iterable[str]) -> List[List[float]]:
        """Embed multiple texts."""

    def embed_query(self, text: str) -> List[float]:
        """Embed one query."""


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", re.UNICODE)


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder.

    This intentionally has no network or model dependency. It normalizes token
    counts into unit-length vectors so LanceDB's vector distance behaves
    consistently across chunk lengths.
    """

    def __init__(self, dimension: int = 384, lowercase: bool = True):
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.lowercase = lowercase

    def embed_documents(self, texts: Iterable[str]) -> List[List[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        text = text or ""
        if self.lowercase:
            text = text.lower()

        vector = [0.0] * self.dimension
        tokens = _TOKEN_RE.findall(text)

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "big", signed=False)
            index = raw % self.dimension
            sign = 1.0 if ((raw >> 8) & 1) == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if not norm:
            return vector
        return [value / norm for value in vector]


def get_default_embedder(dimension: int = 384) -> HashingEmbedder:
    """Return the default offline embedder."""

    return HashingEmbedder(dimension=dimension)


def normalize_openai_base_url(base_url: str) -> str:
    """Normalize a local OpenAI-compatible server URL."""

    base_url = (base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    return base_url


class OpenAICompatibleEmbedder:
    """Embedding client for OpenAI-compatible APIs."""

    def __init__(
        self,
        model: str = DEFAULT_EMBEDDING_MODEL,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        api_key: str = "not-needed",
        dimension: int = DEFAULT_EMBEDDING_DIM,
        timeout: float = 120.0,
    ):
        self.model = model
        self.base_url = normalize_openai_base_url(base_url)
        self.api_key = api_key or "not-needed"
        self.dimension = dimension
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=timeout,
        )

    def embed_documents(self, texts: Iterable[str]) -> List[List[float]]:
        texts = [text or "" for text in texts]
        if not texts:
            return []

        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
        )
        vectors = [
            [float(value) for value in item.embedding]
            for item in response.data
        ]
        if vectors:
            self.dimension = len(vectors[0])
        return vectors

    def embed_query(self, text: str) -> List[float]:
        vectors = self.embed_documents([text])
        return vectors[0] if vectors else []


def build_openai_embedder_from_env(
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> OpenAICompatibleEmbedder:
    """Build the configured OpenAI-compatible embedder.

    Defaults match the user's local endpoint:
    ``http://127.0.0.1:1234`` with ``text-embedding-bge-m3``.
    """

    return OpenAICompatibleEmbedder(
        base_url=base_url or os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        model=model or os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        api_key=api_key or os.getenv("OPENAI_API_KEY", "not-needed"),
        dimension=int(os.getenv("EMBEDDING_DIM", str(DEFAULT_EMBEDDING_DIM))),
    )
