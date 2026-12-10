"""Dense vector store: FAISS (inner product on normalised vectors) with a numpy fallback
so the package still works where faiss-cpu wheels are unavailable."""
from __future__ import annotations

import numpy as np

try:  # pragma: no cover - import guard
    import faiss  # type: ignore

    HAS_FAISS = True
except Exception:  # pragma: no cover
    faiss = None
    HAS_FAISS = False


class VectorStore:
    def __init__(self, vectors: np.ndarray, use_faiss: bool | None = None) -> None:
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.backend = "faiss" if (HAS_FAISS if use_faiss is None else use_faiss and HAS_FAISS) else "numpy"
        if self.backend == "faiss":
            self.index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.index.add(self.vectors)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        k = min(k, len(self.vectors))
        if self.backend == "faiss":
            scores, idx = self.index.search(q, k)
            return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
        sims = (self.vectors @ q[0])
        order = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in order]

    def save(self, path: str) -> None:
        np.save(path, self.vectors)

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        return cls(np.load(path))
