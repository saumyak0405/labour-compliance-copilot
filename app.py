"""Streamlit UI for the Labour Compliance Copilot.

Thin presentation layer only: every result comes from the same code the CLI uses
(`CompliancePipeline`, `ObligationExtractor`, `run_calculation`, `eval/results.json`).
Run:  pip install -e ".[ui]"  &&  lcc ingest  &&  streamlit run app.py
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from lcc.extractor import ObligationExtractor
from lcc.index import DEFAULT_DATA, ingest, load_retriever
from lcc.pipeline import CompliancePipeline
from lcc.providers.factory import DEFAULT_MODELS, build_model_client
from lcc.providers.mock import MockSettings
from lcc.tools.calculators import run_calculation

load_dotenv()
for _n in ("autogen_core", "autogen_agentchat", "autogen_core.events", "httpx"):
    logging.getLogger(_n).setLevel(logging.WARNING)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "eval" / "results.json"
SAMPLES = ROOT / "data" / "samples"
PROVIDERS = ["mock", "openai", "anthropic", "gemini", "ollama"]
KEY_ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}
EXAMPLES = [
    "We have 45 employees in Noida. What are the working-hour and overtime limits, and do we need to register?",
    "Our UP shop employees can only work 8 hours a day and overtime is capped at 50 hours a quarter, right?",
    "An employee earning Rs 19,000 per month: is ESIC applicable and what are the contributions?",
    "Calculate gratuity for last drawn wages Rs 40,000 per month and 7 years 8 months of service.",
    "Can women employees work night shifts in a Ghaziabad commercial establishment, and what facilities must be provided?",
    "We have 60 employees in Lucknow. Which labour law thresholds apply to us?",
    "What is the GST rate on restaurant services?",
]
VERDICT_ICON = {"SUPPORTED": "✅", "PARTIAL": "🟡", "UNSUPPORTED": "❌", "CONFLICTING": "⛔"}

st.set_page_config(page_title="Labour Compliance Copilot", page_icon="⚖️", layout="wide")


def index_dir() -> Path:
    return Path(os.getenv("LCC_INDEX_DIR", ROOT / ".lcc_index"))


@st.cache_resource(show_spinner="Loading index…")
def get_retriever(idx: str):
    return load_retriever(DEFAULT_DATA, Path(idx))


def run(coro):
    return asyncio.run(coro)


def xref_rows(edges, pulled_in: set[str]) -> list[dict]:
    rows = []
    for e in edges:
        src, tgt = retriever.by_id[e.source_chunk_id], retriever.by_id[e.target_chunk_id]
        rows.append({"cited by": f"{src.act}, {src.section}", "reference": e.ref_text,
                     "target": f"{tgt.act}, {tgt.section}",
                     "how": "🔗 pulled in by 1-hop expansion" if e.target_chunk_id in pulled_in else "already retrieved"})
    return rows


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("⚖️ Settings")
default_provider = os.getenv("LCC_LLM_PROVIDER", "mock")
provider = st.sidebar.selectbox("LLM provider", PROVIDERS,
                                index=PROVIDERS.index(default_provider) if default_provider in PROVIDERS else 0)
model = st.sidebar.text_input("Model", value=os.getenv("LCC_LLM_MODEL") or DEFAULT_MODELS.get(provider, ""),
                              disabled=provider == "mock")
max_revisions = st.sidebar.slider("Max verifier revisions", 0, 3, 2)
policy = st.sidebar.radio("Unverified claims after budget", ["strip", "label"], horizontal=True)
xref_on = st.sidebar.toggle("1-hop cross-reference expansion", value=True,
                            help="Pull in provisions that a retrieved provision explicitly cites (e.g. 'under Section 70').")
max_xref = st.sidebar.slider("Max cross-ref chunks per search", 0, 3, 2, disabled=not xref_on)
fault_rate = st.sidebar.slider("Mock fault injection (first draft)", 0.0, 1.0, 0.0, 0.1,
                               disabled=provider != "mock",
                               help="Mock provider only: plants realistic LLM errors so you can watch the verifier fix them.")
st.sidebar.caption("Not legal advice. Corpus is abridged; see data/DATA_NOTICE.md.")

missing_key = KEY_ENV.get(provider) and not os.getenv(KEY_ENV[provider])

# ----------------------------------------------------------------------------- header + index guard
st.title("Indian Labour Compliance Copilot")
st.caption("AutoGen multi-agent RAG · four Labour Codes · UP Shops & Establishments Act (as amended 2025) · "
           "EPFO/ESIC · claim-level verification")

idx = index_dir()
if not (idx / "meta.json").exists():
    st.warning("The retrieval index has not been built yet. Run `lcc ingest` in the project folder, "
               "or build it here (offline, takes a second).")
    st.code("lcc ingest", language="bash")
    if st.button("Build index now", key="build_index"):
        meta = ingest(DEFAULT_DATA, idx)
        st.success(f"Index built: {meta['n_chunks']} chunks.")
        st.rerun()
    st.stop()

meta = json.loads((idx / "meta.json").read_text())
retriever = get_retriever(str(idx))
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Chunks", meta["n_chunks"])
c2.metric("Acts / sources", len(meta["acts"]))
c3.metric("Superseded rules tracked", meta.get("superseded", 0))
c4.metric("Reference edges", retriever.graph.n_edges)
c5.metric("Provider", provider)
if missing_key:
    st.error(f"`{KEY_ENV[provider]}` is not set. Add it to `.env` or switch the provider to `mock`.")

tab_ask, tab_extract, tab_calc, tab_bench, tab_corpus = st.tabs(
    ["💬 Ask", "📄 Obligation extractor", "🧮 Calculator", "📊 Benchmark", "📚 Corpus"])

# ----------------------------------------------------------------------------- ask
with tab_ask:
    example = st.selectbox("Example questions", ["(type your own)"] + EXAMPLES)
    q = st.text_area("Question", value="" if example == "(type your own)" else example, height=90, key="question")
    if st.button("Ask", type="primary", key="ask", disabled=not q.strip() or bool(missing_key)):
        client = build_model_client(provider, model or None, corpus=retriever.chunks,
                                    mock_settings=MockSettings(fault_rate=fault_rate))
        pipe = CompliancePipeline(retriever, client, max_revisions=max_revisions, unverified_policy=policy,
                                  expand_cross_refs=xref_on, max_cross_refs=max_xref)
        with st.spinner("Planner → Retriever → Answerer ⇄ Verifier…"):
            try:
                st.session_state["answer"] = run(pipe.ask(q.strip()))
            except Exception as e:  # surface provider errors instead of a stack trace
                st.session_state.pop("answer", None)
                st.error(f"{type(e).__name__}: {e}")

    ans = st.session_state.get("answer")
    if ans is not None:
        v, b = ans.verification, ans.baseline_verification
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Claims supported", f"{v.count('SUPPORTED')}/{len(v.claims)}" if v else "—")
        m2.metric("First-draft issues", (b.count("UNSUPPORTED") + b.count("CONFLICTING")) if b else 0)
        m3.metric("Revision rounds", ans.revisions_used)
        m4.metric("Claims removed", len(ans.removed_claims))
        if ans.abstained:
            st.info(ans.answer_markdown)
        else:
            st.markdown(ans.answer_markdown)

        with st.expander("🔍 Claim-level verification", expanded=bool(b and not b.approved)):
            for label, rep in (("First draft (round 0)", b), ("Final", v)):
                if rep and rep.claims:
                    st.markdown(f"**{label}**")
                    st.dataframe([{"": VERDICT_ICON[c.verdict], "verdict": c.verdict, "claim": c.claim_text,
                                   "cited": c.cited_source, "fix → " + "target": c.fix_target,
                                   "instruction": c.fix_instruction or ""} for c in rep.claims],
                                 width="stretch", hide_index=True)
        if ans.removed_claims:
            with st.expander("🗑️ Removed (unverifiable) claims"):
                for t in ans.removed_claims:
                    st.markdown(f"- ~~{t}~~")
        if ans.calculations:
            with st.expander("🧮 Deterministic calculations"):
                for c in ans.calculations:
                    st.markdown(f"**{c.kind}**: {c.explanation}")
                    st.json(c.outputs, expanded=False)
        if ans.flags:
            with st.expander("⚠️ Precedence & conflict flags"):
                for f in ans.flags:
                    st.markdown(f"- `{f.kind}`: {f.message}")
        if ans.cross_ref_edges:
            with st.expander(f"🔗 Cross-references (1 hop): {len(ans.cross_ref_chunk_ids)} provision(s) pulled in"):
                st.dataframe(xref_rows(ans.cross_ref_edges, set(ans.cross_ref_chunk_ids)), width="stretch",
                             hide_index=True)
        with st.expander("🧵 Execution trace"):
            st.dataframe([t.model_dump() for t in ans.trace], width="stretch", hide_index=True)
        with st.expander("📎 Evidence pack"):
            for cid in ans.evidence_chunk_ids:
                ch = retriever.by_id.get(cid)
                if ch:
                    badge = ""
                    if cid in ans.cross_ref_chunk_ids:
                        srcs = [retriever.by_id[e.source_chunk_id].section for e in ans.cross_ref_edges
                                if e.target_chunk_id == cid]
                        badge = f"  \n🔗 *pulled in by 1-hop cross-reference from {', '.join(srcs) or 'a retrieved provision'}*"
                    st.markdown(f"**{ch.tag}**{badge}  \n{ch.text}")
        st.download_button("Download answer JSON", ans.model_dump_json(indent=2), "answer.json", "application/json")

# ----------------------------------------------------------------------------- extractor
with tab_extract:
    samples = sorted(p.name for p in SAMPLES.glob("*.txt"))
    src = st.radio("Input", ["Sample notification", "Paste text"], horizontal=True)
    if src == "Sample notification":
        name = st.selectbox("Sample", samples)
        text = (SAMPLES / name).read_text(encoding="utf-8")
        if name.startswith("HYPOTHETICAL"):
            st.caption("⚠️ Synthetic notification created only to demo diffing.")
        st.text_area("Notification text", text, height=200, disabled=True, key="sample_text")
    else:
        text = st.text_area("Paste a new notification / circular", height=200, key="pasted_text")
    if st.button("Extract obligations", type="primary", key="extract", disabled=not text.strip() or bool(missing_key)):
        client = build_model_client(provider, model or None, corpus=retriever.chunks)
        with st.spinner("Retrieving prior rules and diffing…"):
            ex = ObligationExtractor(retriever, client, expand_cross_refs=xref_on, max_cross_refs=max_xref)
            st.session_state["extraction"] = run(ex.extract(text))
            st.session_state["extraction_trace"] = ex.trace
    out = st.session_state.get("extraction")
    if out is not None:
        st.subheader(out.title)
        st.caption(f"{out.issuing_authority} · effective {out.effective_date or 'n/a'} · {out.state}")
        st.markdown("**What changed vs. prior rules**")
        st.dataframe([{"aspect": c.aspect, "previous": c.previous_value or "—", "new": c.new_value,
                       "prior rule": f"{c.prior_citation.act}, {c.prior_citation.section}" if c.prior_citation else "—",
                       "note": c.note} for c in out.what_changed], width="stretch", hide_index=True)
        a, b_ = st.columns(2)
        with a:
            st.markdown("**Action items**")
            for item in out.action_items:
                st.checkbox(item, key=f"ai-{hash(item)}")
        with b_:
            for label, items in (("Applies to", out.applies_to), ("Deadlines", out.deadline), ("Penalties", out.penalty)):
                if items:
                    st.markdown(f"**{label}**")
                    for i in items:
                        st.markdown(f"- {i}")
        if out.related_cross_refs:
            with st.expander(f"🔗 Cross-references among related provisions ({len(out.related_cross_refs)})"):
                st.dataframe(xref_rows(out.related_cross_refs, set()), width="stretch", hide_index=True)
        for t in st.session_state.get("extraction_trace", []):
            st.caption(f"trace · {t.step}: {t.detail}")
        with st.expander("ObligationExtraction JSON"):
            st.json(json.loads(out.model_dump_json()))

# ----------------------------------------------------------------------------- calculator
with tab_calc:
    kind = st.selectbox("Calculation", ["epf", "esic", "gratuity", "overtime", "bonus", "applicability"])
    col_a, col_b = st.columns(2)
    params: dict = {}
    if kind in ("epf", "esic", "gratuity", "overtime", "bonus"):
        params["monthly_wage"] = col_a.number_input("Monthly wage (Rs)", 0.0, 10_000_000.0, 18_000.0, 500.0)
    if kind == "gratuity":
        params["last_drawn_monthly_wage"] = params["monthly_wage"]
        params["years_of_service"] = col_b.number_input("Years of service", 0.0, 60.0, 5.5, 0.25)
        params["fixed_term"] = col_b.checkbox("Fixed term employee")
    if kind == "overtime":
        params["overtime_hours"] = col_b.number_input("Overtime hours", 0.0, 500.0, 10.0, 1.0)
        params["quarterly_overtime_hours"] = col_b.number_input("Overtime hours this quarter (UP cap check)", 0.0, 1000.0, 60.0, 1.0)
        params["state"] = "Uttar Pradesh" if col_b.checkbox("Uttar Pradesh establishment", True) else None
    if kind == "applicability":
        params["headcount"] = int(col_a.number_input("Headcount", 0, 100_000, 45, 1))
        params["state"] = "Uttar Pradesh" if col_b.checkbox("Uttar Pradesh establishment", True, key="app_up") else None
    if st.button("Calculate", type="primary", key="calc"):
        r = run_calculation(kind, params)
        st.success(r.explanation)
        st.json(r.outputs)
        st.markdown("**Statutory basis:** " + "; ".join(f"{b.act}, {b.section}" for b in r.basis))
        for cav in r.caveats:
            st.caption(f"⚠️ {cav}")

# ----------------------------------------------------------------------------- benchmark
with tab_bench:
    if not RESULTS.exists():
        st.info("No benchmark results yet. Run `lcc eval` (or click below).")
    else:
        res = json.loads(RESULTS.read_text())
        ex = res.get("extra", {})
        st.caption(f"Provider: `{res['provider']}` · n={res['n_questions']}"
                   + (f" · mock fault rate {ex.get('fault_rate')}" if res["provider"] == "mock" else ""))
        rows = [
            ("Atomic claim faithfulness", f"{ex.get('baseline_faithfulness', 0):.1%}", f"{res['faithfulness']:.1%}"),
            ("Unsupported / conflicting claims", res["baseline_unsupported_claims"], res["verified_unsupported_claims"]),
            ("Citation precision", "—", f"{res['citation_precision']:.1%}"),
            ("Citation recall (gold sections)", "—", f"{res['citation_recall']:.1%}"),
            ("Abstention accuracy (out-of-scope)", "—", f"{res['abstention_accuracy']:.1%}"),
            ("Stale (superseded) citation rate", "—", f"{ex.get('stale_citation_rate', 0):.1%}"),
            ("Key-fact recall", "—", f"{ex.get('key_fact_recall', 0):.1%}"),
        ]
        st.dataframe([{"metric": m, "baseline (no verifier)": str(b), "verified loop": str(v)} for m, b, v in rows],
                     width="stretch", hide_index=True)
        if res["provider"] == "mock":
            st.caption("Mock-mode numbers validate the pipeline (planted faults are repaired); they are not a measure "
                       "of LLM quality. Run `python -m eval.run_eval --provider <llm> --fault-rate 0` for that.")
        with st.expander("Per-question results"):
            st.dataframe(res["items"], width="stretch", hide_index=True)
    if st.button("Re-run benchmark with mock provider (offline, ~3 s)", key="bench"):
        from eval.run_eval import main as eval_main

        with st.spinner("Running 30 questions…"):
            run(eval_main(provider="mock", out=RESULTS, fault_rate=0.6))
        st.rerun()

# ----------------------------------------------------------------------------- corpus
with tab_corpus:
    acts = sorted({c.act for c in retriever.chunks})
    sel = st.multiselect("Acts", acts, default=acts)
    show_sup = st.checkbox("Show superseded provisions", True)
    g = retriever.graph
    rows = [{"act": c.act, "section": c.section, "state": c.state, "date": c.date, "status": c.status,
             "supersedes": c.supersedes_ref or "",
             "cites": ", ".join(retriever.by_id[e.target_chunk_id].section for e in g.neighbours(c.chunk_id)),
             "cited by": ", ".join(retriever.by_id[e.source_chunk_id].section for e in g.referenced_by(c.chunk_id)),
             "text": c.text}
            for c in retriever.chunks if c.act in sel and (show_sup or c.status != "superseded")]
    st.dataframe(rows, width="stretch", hide_index=True)
