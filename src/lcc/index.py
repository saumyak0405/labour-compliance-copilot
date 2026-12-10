"""Build / persist / load the retrieval index."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from lcc.ingest.loaders import load_corpus
from lcc.retrieval.embeddings import build_embedder
from lcc.retrieval.hybrid import HybridRetriever
from lcc.schemas import Chunk

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = Path(os.getenv("LCC_DATA_DIR", ROOT / "data"))
DEFAULT_INDEX = Path(os.getenv("LCC_INDEX_DIR", ROOT / ".lcc_index"))


def ingest(data_dir: Path = DEFAULT_DATA, index_dir: Path = DEFAULT_INDEX, embedder_kind: str | None = None) -> dict:
    chunks = load_corpus(data_dir)
    embedder = build_embedder(embedder_kind)
    r = HybridRetriever(chunks, embedder)
    index_dir.mkdir(parents=True, exist_ok=True)
    with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c.model_dump_json() + "\n")
    np.save(index_dir / "vectors.npy", r.store.vectors)
    meta = {"embedder": embedder_kind or os.getenv("LCC_EMBEDDINGS", "hash"), "n_chunks": len(chunks),
            "acts": sorted({c.act for c in chunks}), "backend": r.store.backend,
            "superseded": sum(c.status == "superseded" for c in chunks),
            "cross_ref_edges": r.graph.n_edges,
            "draft_rules": sum(c.status == "draft_rules" for c in chunks)}
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_retriever(data_dir: Path = DEFAULT_DATA, index_dir: Path = DEFAULT_INDEX,
                   embedder_kind: str | None = None) -> HybridRetriever:
    kind = embedder_kind or os.getenv("LCC_EMBEDDINGS", "hash")
    meta_p = index_dir / "meta.json"
    if meta_p.exists() and json.loads(meta_p.read_text()).get("embedder") == kind and kind != "hash":
        # reuse stored vectors for paid embedders (avoid re-embedding cost)
        chunks = [Chunk.model_validate_json(l) for l in (index_dir / "chunks.jsonl").read_text().splitlines() if l]
        return HybridRetriever(chunks, build_embedder(kind), vectors=np.load(index_dir / "vectors.npy"))
    return HybridRetriever(load_corpus(data_dir), build_embedder(kind))
