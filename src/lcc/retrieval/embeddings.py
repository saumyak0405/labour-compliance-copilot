"""Embedding providers behind one tiny interface.

`HashingEmbedder` is deterministic and offline (word uni/bi-grams + char 4-grams hashed
with md5, signed, L2-normalised) so unit tests and CI never need a network or a GPU.
Real providers are selected with `LCC_EMBEDDINGS` = hash | openai | ollama | sentence-transformers.
"""
from __future__ import annotations

import hashlib
import os
from typing import Protocol

import numpy as np

from lcc.retrieval.text import tokenize


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def _feats(self, text: str) -> list[str]:
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        joined = " ".join(toks)
        feats += [f"#{joined[i:i + 4]}" for i in range(0, max(0, len(joined) - 3), 2)]
        return feats

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for f in self._feats(text):
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                w = 0.5 if f.startswith("#") else 1.0
                out[row, h % self.dim] += w if (h >> 64) & 1 else -w
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class OpenAIEmbedder:  # pragma: no cover - network
    def __init__(self, model: str = "text-embedding-3-small") -> None:
        from openai import OpenAI

        self.client, self.model, self.dim = OpenAI(), model, 1536

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        arr = np.array([d.embedding for d in resp.data], dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)


class OllamaEmbedder:  # pragma: no cover - network
    def __init__(self, model: str = "nomic-embed-text") -> None:
        import json
        import urllib.request

        self._json, self._req = json, urllib.request
        self.host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.model, self.dim = model, 768

    def embed(self, texts: list[str]) -> np.ndarray:
        body = self._json.dumps({"model": self.model, "input": texts}).encode()
        req = self._req.Request(f"{self.host}/api/embed", body, {"Content-Type": "application/json"})
        data = self._json.loads(self._req.urlopen(req).read())
        arr = np.array(data["embeddings"], dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)


class SentenceTransformerEmbedder:  # pragma: no cover - heavy
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer

        self.m = SentenceTransformer(model)
        self.dim = self.m.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.m.encode(texts, normalize_embeddings=True), dtype=np.float32)


def build_embedder(kind: str | None = None) -> Embedder:
    kind = (kind or os.getenv("LCC_EMBEDDINGS", "hash")).lower()
    model = os.getenv("LCC_EMBEDDING_MODEL")
    if kind == "hash":
        return HashingEmbedder()
    if kind == "openai":
        return OpenAIEmbedder(model or "text-embedding-3-small")
    if kind == "ollama":
        return OllamaEmbedder(model or "nomic-embed-text")
    if kind in ("st", "sentence-transformers"):
        return SentenceTransformerEmbedder(model or "BAAI/bge-small-en-v1.5")
    raise ValueError(f"unknown embedder {kind!r}")
