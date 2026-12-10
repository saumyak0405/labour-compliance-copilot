"""Benchmark: 30 Indian labour-compliance questions.

Metrics
- Atomic claim faithfulness  = SUPPORTED claims / all claims in the final answer
- Citation precision         = citations grounded in retrieved evidence AND attached to verified claims / all citations
- Citation recall            = gold [act, section] citations present in the answer / gold citations
- Abstention accuracy        = out-of-scope questions correctly declined
- Stale-citation rate        = answers citing a superseded provision listed in `must_not_cite`
- Key-fact recall            = expected facts (figures / phrases) present in the answer
- Ablation                   = first draft (no verifier, "baseline") vs after the verifier loop

Usage:  python -m eval.run_eval [--provider mock|openai|...] [--fault-rate 0.6]
With the offline mock provider, `fault_rate` injects realistic first-draft errors so the
ablation measures the verifier loop; with a real LLM set it to 0 (errors are organic).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lcc.index import load_retriever  # noqa: E402
from lcc.pipeline import CompliancePipeline  # noqa: E402
from lcc.providers.factory import build_model_client  # noqa: E402
from lcc.providers.mock import MockSettings  # noqa: E402
from lcc.schemas import EvalItemResult, EvalReport, VerificationReport, norm_ref  # noqa: E402

DATASET = ROOT / "eval" / "qa_dataset.json"


def _key(act: str, section: str) -> tuple[str, str]:
    return norm_ref(act), norm_ref(section)


def _unsupported(r: VerificationReport | None) -> int:
    return 0 if r is None else r.count("UNSUPPORTED") + r.count("CONFLICTING")


def _norm(s: str) -> str:
    return s.lower().replace(",", "")


async def main(provider: str | None = None, out: Path | None = None, fault_rate: float = 0.6,
               max_revisions: int = 2, limit: int | None = None) -> EvalReport:
    data = json.loads(DATASET.read_text())[:limit]
    retriever = load_retriever()
    items: list[EvalItemResult] = []
    stale_hits, fact_hits, fact_total = 0, 0, 0
    per_item_extra = []
    for d in data:
        client = build_model_client(provider, corpus=retriever.chunks, mock_settings=MockSettings(fault_rate=fault_rate))
        pipe = CompliancePipeline(retriever, client, max_revisions=max_revisions)
        ans = await pipe.ask(d["question"])
        final = ans.verification
        base = ans.baseline_verification or final
        evidence_ids = set(ans.evidence_chunk_ids)
        verified_idx = {c.statement_index for c in (final.claims if final else [])
                        if c.verdict in ("SUPPORTED", "PARTIAL")}
        bad_idx = {c.statement_index for c in (final.claims if final else [])
                   if c.verdict in ("UNSUPPORTED", "CONFLICTING")}
        cits, grounded = [], 0
        for i, st in enumerate(ans.statements):
            for c in st.citations:
                cits.append(_key(c.act, c.section))
                ch = retriever.lookup(c.act, c.section)
                if ch and ch.chunk_id in evidence_ids and i in verified_idx and i not in bad_idx:
                    grounded += 1
        gold = {_key(g["act"], g["section"]) for g in d["gold_citations"]}
        hit = len(gold & set(cits))
        stale = bool({_key(m["act"], m["section"]) for m in d["must_not_cite"]} & set(cits))
        stale_hits += stale
        text = _norm(ans.answer_markdown)
        facts = [f for f in d["expected_facts"] if _norm(f) in text]
        fact_hits += len(facts)
        fact_total += len(d["expected_facts"])
        per_item_extra.append({"id": d["id"], "stale_citation": stale, "facts_found": facts,
                               "faults_injected": getattr(client, "injected_faults", [])})
        items.append(EvalItemResult(
            id=d["id"], category=d["category"], question=d["question"], answerable=d["answerable"],
            abstained=ans.abstained,
            baseline_claims=len(base.claims) if base else 0, baseline_unsupported=_unsupported(base),
            final_claims=len(final.claims) if final else 0,
            final_supported=final.count("SUPPORTED") if final else 0,
            final_partial=final.count("PARTIAL") if final else 0,
            final_unsupported=_unsupported(final),
            citations_total=len(cits), citations_grounded=grounded,
            gold_citations=len(gold), gold_hit=hit, revisions_used=ans.revisions_used,
        ))

    def ratio(a: float, b: float) -> float:
        return round(a / b, 4) if b else 0.0

    ans_items = [i for i in items if i.answerable]
    oos = [i for i in items if not i.answerable]
    base_claims = sum(i.baseline_claims for i in items)
    fin_claims = sum(i.final_claims for i in items)
    report = EvalReport(
        provider=provider or "mock",
        n_questions=len(items),
        faithfulness=ratio(sum(i.final_supported for i in items), fin_claims),
        faithfulness_incl_partial=ratio(sum(i.final_supported + i.final_partial for i in items), fin_claims),
        citation_precision=ratio(sum(i.citations_grounded for i in items), sum(i.citations_total for i in items)),
        citation_recall=ratio(sum(i.gold_hit for i in ans_items), sum(i.gold_citations for i in ans_items)),
        abstention_accuracy=ratio(sum(i.abstained for i in oos), len(oos)),
        false_abstention_rate=ratio(sum(i.abstained for i in ans_items), len(ans_items)),
        baseline_unsupported_rate=ratio(sum(i.baseline_unsupported for i in items), base_claims),
        verified_unsupported_rate=ratio(sum(i.final_unsupported for i in items), fin_claims),
        baseline_unsupported_claims=sum(i.baseline_unsupported for i in items),
        verified_unsupported_claims=sum(i.final_unsupported for i in items),
        avg_revisions=ratio(sum(i.revisions_used for i in items), len(items)),
        items=items,
    )
    extra = {"stale_citation_rate": ratio(stale_hits, len(items)),
             "key_fact_recall": ratio(fact_hits, fact_total),
             "baseline_faithfulness": ratio(base_claims - report.baseline_unsupported_claims, base_claims),
             "fault_rate": fault_rate, "per_item": per_item_extra}
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({**json.loads(report.model_dump_json()), "extra": extra}, indent=2))
    _print_table(report, extra)
    return report


def _print_table(r: EvalReport, extra: dict) -> None:
    rows = [
        ("Atomic claim faithfulness (SUPPORTED/total)", f"{extra['baseline_faithfulness']:.1%}", f"{r.faithfulness:.1%}"),
        ("Unsupported/conflicting claims", f"{r.baseline_unsupported_claims}", f"{r.verified_unsupported_claims}"),
        ("Unsupported claim rate", f"{r.baseline_unsupported_rate:.1%}", f"{r.verified_unsupported_rate:.1%}"),
        ("Citation precision", "—", f"{r.citation_precision:.1%}"),
        ("Citation recall (gold sections)", "—", f"{r.citation_recall:.1%}"),
        ("Abstention accuracy (out-of-scope)", "—", f"{r.abstention_accuracy:.1%}"),
        ("False abstention rate (answerable)", "—", f"{r.false_abstention_rate:.1%}"),
        ("Stale (superseded) citation rate", "—", f"{extra['stale_citation_rate']:.1%}"),
        ("Key-fact recall", "—", f"{extra['key_fact_recall']:.1%}"),
        ("Avg revision rounds", "0", f"{r.avg_revisions:.2f}"),
    ]
    print(f"\n| Metric ({r.provider}, n={r.n_questions}) | Baseline (no verifier) | Verified loop |")
    print("|---|---|---|")
    for name, b, v in rows:
        print(f"| {name} | {b} | {v} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=None)
    ap.add_argument("--fault-rate", type=float, default=0.6)
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "results.json")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    for n in ("autogen_core", "autogen_agentchat", "autogen_core.events"):
        logging.getLogger(n).setLevel(logging.WARNING)
    asyncio.run(main(a.provider, a.out, a.fault_rate, limit=a.limit))
