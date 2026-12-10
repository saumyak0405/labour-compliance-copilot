"""Statutory cross-reference extraction + a lightweight directed reference graph.

Statutes point at each other ("minimum bonus payable under Section 26", "offences under
Section 20(1)", "Section 53 of the Code on Social Security, 2020", "Notification G.S.R.
609(E)"). Plain similarity search often misses the referenced provision because it shares
few words with the question. The graph lets retrieval do ONE bounded hop from a top-ranked
chunk to the provisions it cites.

No graph database: two dicts (outgoing / incoming edges) built once at index time.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict

from lcc.schemas import Chunk, CrossRefEdge, norm_ref

RefKind = Literal["section", "notification", "rule", "clause"]

_SEC = r"(\d+[A-Z]?(?:-[A-Z])?(?:\(\w+\))*)"
# "of the <Act name ... YYYY>": take everything up to the year, then match against known acts
_ACT = r"(?:the\s+)?([A-Z][^.;:\n]{2,100}?\b(?:1[89]|20)\d{2})\b"
SECTION_RE = re.compile(r"\b(?:[Ss]ection|[Ss]\.)\s+" + _SEC + r"(?:\s+of\s+" + _ACT + r")?")
RULE_RE = re.compile(r"\b[Rr]ule\s+(\d+[A-Z]?(?:\(\w+\))*)(?:\s+of\s+" + _ACT + r")?")
CLAUSE_RE = re.compile(r"\b[Cc]lause\s+\((\w+)\)\s+of\s+(?:[Ss]ection|[Ss]ub-section)\s+" + _SEC)
NOTIF_RE = re.compile(r"\b((?:G\.S\.R\.|S\.O\.)\s*\d+\s*\(E\))")


class RawRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: RefKind
    ref: str                     # normalised label, e.g. "Section 20(1)", "G.S.R. 609(E)"
    act: Optional[str] = None    # explicit act name if the text names one
    text: str                    # the matched surface text


def extract_refs(text: str) -> list[RawRef]:
    """Find explicit statutory references in free text (deduplicated, in order)."""
    out: list[RawRef] = []
    for m in CLAUSE_RE.finditer(text):
        out.append(RawRef(kind="clause", ref=f"Section {m.group(2)}", text=m.group(0)))
    for m in SECTION_RE.finditer(text):
        act = (m.group(2) or "").strip(" ,") or None
        out.append(RawRef(kind="section", ref=f"Section {m.group(1)}", act=act, text=m.group(0).strip()))
    for m in RULE_RE.finditer(text):
        act = (m.group(2) or "").strip(" ,") or None
        out.append(RawRef(kind="rule", ref=f"Rule {m.group(1)}", act=act, text=m.group(0).strip()))
    for m in NOTIF_RE.finditer(text):
        out.append(RawRef(kind="notification", ref=re.sub(r"\s+", "", m.group(1)).replace("(E)", "(E)"),
                          text=m.group(0)))
    seen, uniq = set(), []
    for r in out:
        key = (r.kind, norm_ref(r.ref), norm_ref(r.act or ""))
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    return uniq


def _parent_labels(label: str) -> list[str]:
    """'Section 20(1)(a)' -> ['Section 20(1)(a)', 'Section 20(1)', 'Section 20']"""
    labels = [label]
    while re.search(r"\(\w+\)$", labels[-1]):
        labels.append(re.sub(r"\(\w+\)$", "", labels[-1]))
    return labels


class ReferenceGraph:
    """Directed graph chunk -> referenced chunks, with reverse (incoming) index."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = {c.chunk_id: c for c in chunks}
        self._acts = sorted({c.act for c in chunks}, key=len, reverse=True)
        self._by_ref: dict[tuple[str, str], list[Chunk]] = defaultdict(list)
        for c in chunks:
            self._by_ref[(norm_ref(c.act), norm_ref(c.section))].append(c)
        self.out_edges: dict[str, list[CrossRefEdge]] = defaultdict(list)
        self.in_edges: dict[str, list[CrossRefEdge]] = defaultdict(list)
        self.unresolved: list[tuple[str, RawRef]] = []
        for c in chunks:
            for raw in extract_refs(c.text):
                targets = self.resolve(raw, c)
                if not targets:
                    self.unresolved.append((c.chunk_id, raw))
                for t in targets:
                    e = CrossRefEdge(source_chunk_id=c.chunk_id, target_chunk_id=t.chunk_id, kind=raw.kind,
                                     ref_text=raw.text, cross_act=t.act != c.act)
                    self.out_edges[c.chunk_id].append(e)
                    self.in_edges[t.chunk_id].append(e)

    # ------------------------------------------------------------------ resolution
    def _match_act(self, name: Optional[str], default: str) -> Optional[str]:
        if not name:
            return default
        n = norm_ref(name)
        for act in self._acts:
            a = norm_ref(act)
            if a == n or a in n or n in a:
                return act
        return None  # names an act that is not in the corpus

    def resolve(self, raw: RawRef, source: Chunk) -> list[Chunk]:
        if raw.kind == "notification":
            key = norm_ref(raw.ref).replace(" ", "")
            return [c for c in self.chunks.values() if key in norm_ref(c.section).replace(" ", "")
                    and c.chunk_id != source.chunk_id]
        act = self._match_act(raw.act, source.act)
        if act is None:
            return []
        for label in _parent_labels(raw.ref):
            hits = [c for c in self._by_ref.get((norm_ref(act), norm_ref(label)), [])
                    if c.chunk_id != source.chunk_id and not (c.act == source.act and c.section == source.section)]
            if hits:
                return hits
        return []

    # ------------------------------------------------------------------ queries
    def neighbours(self, chunk_id: str) -> list[CrossRefEdge]:
        return list(self.out_edges.get(chunk_id, []))

    def referenced_by(self, chunk_id: str) -> list[CrossRefEdge]:
        return list(self.in_edges.get(chunk_id, []))

    @property
    def n_edges(self) -> int:
        return sum(len(v) for v in self.out_edges.values())
