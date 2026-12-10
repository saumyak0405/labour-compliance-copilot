"""Okapi BM25 (no external dependency). Documents are indexed with their act + section
header prepended so exact section/circular ids get a strong lexical match."""
from __future__ import annotations

import math
from collections import Counter

from lcc.retrieval.text import tokenize


class BM25Index:
    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.72) -> None:
        self.k1, self.b = k1, b
        self.docs_tf = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.docs_tf]
        self.avgdl = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df: Counter[str] = Counter()
        for tf in self.docs_tf:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, dl in zip(self.docs_tf, self.lens):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            out.append(s)
        return out
