"""Pydantic v2 models for every boundary in the pipeline.

Agents exchange JSON that is validated against these models, so a malformed
LLM output fails loudly at the boundary instead of leaking into the answer.
"""
from __future__ import annotations

from datetime import date as Date
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

Status = Literal["active", "superseded", "draft_rules"]
Verdict = Literal["SUPPORTED", "PARTIAL", "UNSUPPORTED", "CONFLICTING"]
FixTarget = Literal["retriever", "answerer", "none"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- corpus
class Chunk(_Strict):
    chunk_id: str
    text: str
    act: str
    section: str
    state: str = "Central"
    date: str = Field(description="ISO YYYY-MM-DD (commencement / effective date)")
    status: Status = "active"
    supersedes_ref: Optional[str] = None
    title: str = ""
    parent_id: Optional[str] = None
    doc_id: str = ""
    authority: str = ""
    source_url: str = ""

    @field_validator("date")
    @classmethod
    def _iso(cls, v: str) -> str:
        Date.fromisoformat(v)
        return v

    @property
    def tag(self) -> str:
        return f"[{self.act} | {self.section} | {self.state} | {self.date} | {self.status}]"

    @property
    def ref_key(self) -> str:
        """Stable key used by `supersedes_ref` and citation matching."""
        return f"{self.act}::{self.section}"


class Citation(_Strict):
    act: str
    section: str
    state: Optional[str] = None
    date: Optional[str] = None

    def key(self) -> tuple[str, str]:
        return (norm_ref(self.act), norm_ref(self.section))

    def __str__(self) -> str:
        return f"[{self.act}, {self.section}]"


def norm_ref(s: str) -> str:
    return " ".join(s.lower().replace("’", "'").replace(".", "").split())


# --------------------------------------------------------------------------- retrieval
class MetadataFilter(_Strict):
    act: Optional[str] = None
    section: Optional[str] = None
    state: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    include_superseded: bool = False


class CrossRefEdge(_Strict):
    """Directed statutory reference: source chunk's text cites the target provision."""
    source_chunk_id: str
    target_chunk_id: str
    kind: Literal["section", "notification", "rule", "clause"]
    ref_text: str
    cross_act: bool = False


class RetrievedChunk(_Strict):
    chunk: Chunk
    rrf_score: float
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    sub_query_id: Optional[str] = None
    # set when the chunk was pulled in by 1-hop cross-reference expansion (not by search rank)
    is_cross_ref: bool = False
    referenced_from: list[str] = Field(default_factory=list)
    ref_reason: Optional[str] = None


class PrecedenceFlag(_Strict):
    kind: Literal[
        "CENTRAL_STATE_OVERLAP",
        "SUPERSEDED_EXCLUDED",
        "SUPERSEDED_IN_EVIDENCE",
        "DRAFT_RULES",
        "CENTRAL_RULES_SCOPE",
        "STATE_NOT_IN_CORPUS",
    ]
    message: str
    chunk_ids: list[str] = Field(default_factory=list)


class RetrievalResult(_Strict):
    chunks: list[RetrievedChunk]
    flags: list[PrecedenceFlag] = Field(default_factory=list)
    cross_ref_edges: list[CrossRefEdge] = Field(default_factory=list)


# --------------------------------------------------------------------------- planning
CalcKind = Literal["epf", "esic", "gratuity", "overtime", "bonus", "applicability"]


class CalcRequest(_Strict):
    kind: CalcKind
    params: dict[str, Any] = Field(default_factory=dict)


class SubQuery(_Strict):
    id: str
    question: str
    topic: str
    target_act: Optional[str] = None
    state: Optional[str] = None
    include_superseded: bool = False


class QueryPlan(_Strict):
    original_query: str
    state: Optional[str] = None
    headcount: Optional[int] = None
    monthly_wage: Optional[float] = None
    years_of_service: Optional[float] = None
    target_acts: list[str] = Field(default_factory=list)
    sub_queries: list[SubQuery] = Field(default_factory=list)
    calculations: list[CalcRequest] = Field(default_factory=list)
    out_of_scope: bool = False
    reasoning: str = ""


# --------------------------------------------------------------------------- tools
class CalcResult(_Strict):
    kind: CalcKind
    inputs: dict[str, Any]
    outputs: dict[str, Any]
    explanation: str
    basis: list[Citation]
    caveats: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- evidence/answers
class EvidencePack(_Strict):
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    flags: list[PrecedenceFlag] = Field(default_factory=list)
    cross_ref_edges: list[CrossRefEdge] = Field(default_factory=list)

    def find(self, cit: Citation) -> Optional[Chunk]:
        for rc in self.chunks:
            if (norm_ref(rc.chunk.act), norm_ref(rc.chunk.section)) == cit.key():
                return rc.chunk
        return None

    def render(self) -> str:
        lines = []
        for rc in self.chunks:
            xref = f" [cross-ref: {rc.ref_reason}]" if rc.is_cross_ref else ""
            lines.append(f"{rc.chunk.tag} (id={rc.chunk.chunk_id}){xref}\n{rc.chunk.text}")
        return "\n\n".join(lines)


class Statement(_Strict):
    text: str
    citations: list[Citation] = Field(default_factory=list)
    jurisdiction: str = "Central"
    kind: Literal["fact", "calculation"] = "fact"
    label: Optional[str] = None  # e.g. "UNVERIFIED" when budget exhausted


class DraftAnswer(_Strict):
    summary: str = ""
    statements: list[Statement] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    abstain: bool = False
    abstain_reason: Optional[str] = None


class ClaimCheck(_Strict):
    claim_id: str
    statement_index: int
    claim_text: str
    cited_source: Optional[str] = None
    verdict: Verdict
    evidence_span: Optional[str] = None
    fix_instruction: Optional[str] = None
    fix_target: FixTarget = "none"
    repair_query: Optional[str] = None
    checked_by: list[str] = Field(default_factory=list)


class VerificationReport(_Strict):
    round: int
    claims: list[ClaimCheck] = Field(default_factory=list)

    @property
    def approved(self) -> bool:
        return all(c.verdict in ("SUPPORTED", "PARTIAL") for c in self.claims)

    def count(self, verdict: str) -> int:
        return sum(1 for c in self.claims if c.verdict == verdict)


class TraceEvent(_Strict):
    step: str
    agent: str
    round: int = 0
    detail: str = ""
    duration_ms: float = 0.0


class ComplianceAnswer(_Strict):
    query: str
    plan: QueryPlan
    answer_markdown: str
    statements: list[Statement]
    calculations: list[CalcResult] = Field(default_factory=list)
    flags: list[PrecedenceFlag] = Field(default_factory=list)
    verification: Optional[VerificationReport] = None
    baseline_verification: Optional[VerificationReport] = None
    revisions_used: int = 0
    removed_claims: list[str] = Field(default_factory=list)
    abstained: bool = False
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    cross_ref_chunk_ids: list[str] = Field(default_factory=list)
    cross_ref_edges: list[CrossRefEdge] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)


# --------------------------------------------------------------------------- extractor
class ChangeItem(_Strict):
    aspect: str
    new_value: str
    previous_value: Optional[str] = None
    prior_citation: Optional[Citation] = None
    note: str = ""


class ObligationExtraction(_Strict):
    title: str
    issuing_authority: str
    effective_date: Optional[str] = None
    state: str = "Central"
    what_changed: list[ChangeItem] = Field(default_factory=list)
    applies_to: list[str] = Field(default_factory=list)
    deadline: list[str] = Field(default_factory=list)
    penalty: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)
    related_cross_refs: list[CrossRefEdge] = Field(default_factory=list)


# --------------------------------------------------------------------------- eval
class EvalItemResult(_Strict):
    id: str
    category: str
    question: str
    answerable: bool
    abstained: bool
    baseline_claims: int
    baseline_unsupported: int
    final_claims: int
    final_supported: int
    final_partial: int
    final_unsupported: int
    citations_total: int
    citations_grounded: int
    gold_citations: int
    gold_hit: int
    revisions_used: int


class EvalReport(_Strict):
    provider: str
    n_questions: int
    faithfulness: float
    faithfulness_incl_partial: float
    citation_precision: float
    citation_recall: float
    abstention_accuracy: float
    false_abstention_rate: float
    baseline_unsupported_rate: float
    verified_unsupported_rate: float
    baseline_unsupported_claims: int
    verified_unsupported_claims: int
    avg_revisions: float
    items: list[EvalItemResult]
