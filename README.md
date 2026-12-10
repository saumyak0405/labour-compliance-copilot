# Labour Compliance Copilot 🇮🇳

**A multi-agent (AutoGen) compliance copilot for Indian labour law.** It answers employer questions across the
four Labour Codes, the **Uttar Pradesh Shops & Establishments Act (as amended 2025)** and EPFO/ESIC notifications.
Every atomic claim is checked against a cited source before the answer reaches the user.

![CI](https://github.com/saumyak0405/labour-compliance-copilot/actions/workflows/ci.yml/badge.svg) ![tests](https://img.shields.io/badge/tests-70%20passing%20offline-brightgreen) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![autogen](https://img.shields.io/badge/AutoGen-0.7-purple) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

![demo](assets/demo.gif)

```
$ lcc ask "Our UP shop employees can only work 8 hours a day and overtime is capped at 50 hours a quarter, right?" --fault-rate 1.0

State law (Uttar Pradesh)
- ...no employer shall require or allow an adult employee to work for more than nine hours on any day or
  forty-eight hours in any week. [UP Dookan Aur Vanijya Adhishthan Adhiniyam, 1962, Section 6]
- Including overtime, total working hours shall not exceed eleven hours on any day, and overtime shall not
  exceed one hundred and forty-four (144) hours in a quarter. [..., Section 6]
Caveats & precedence
- Older rule Section 6 (1962 text) matched the query but is superseded by Section 6 (2025-11-19); the newer rule is used.
Verification
- 9/9 atomic claims SUPPORTED after 1 revision round(s).
```

---

## Why this design: how legal RAG fails, and the fix for each

| Failure mode in compliance RAG | What goes wrong | How this repo handles it |
|---|---|---|
| **Stale law** | A superseded circular, draft rule or pre-amendment section ranks highly and gets quoted as current law | Each chunk carries `status` and `supersedes_ref`. Retrieval excludes superseded text but **flags** that an older rule matched and which newer rule replaced it (`SUPERSEDED_EXCLUDED`). Citing a superseded provision is a hard `CONFLICTING` verdict. |
| **Wrong rule-making authority** | Central Rules get applied to a private UP shop as if rollout were uniform | Central Rules (notified 8 May 2026) carry a `CENTRAL_RULES_SCOPE` caveat: they bind only where the Central Government is the appropriate government; State rules vary and are flagged, not assumed. |
| **Multi-jurisdiction blind spots** | One noisy search returns either the Central Code or the State Act, not both | The **Query Planner** splits the question into one sub-query per (topic, act), e.g. OSH Code + UP S&E Act + Code on Wages. A coverage guard re-runs any sub-query the LLM skipped. `CENTRAL_STATE_OVERLAP` makes the answer separate Central from State applicability. |
| **Hallucinated numbers** | LLMs get thresholds and arithmetic wrong (EPF ceiling, ESIC contributions, gratuity) | A pure-Python `statutory_calculator` tool does the arithmetic. The LLM only picks the parameters. Every number in a claim must appear in the cited text or in the calculator output. |
| **Provisions that point elsewhere** | "...retrenched under Section 70" or "offences under Section 20(1)": the cited provision shares few words with the question, so similarity search misses it | A lightweight **reference graph** (regex citation parser → resolved `chunk_id` edges, outgoing + incoming) lets retrieval take **one bounded hop**: provisions cited by top-ranked chunks are pulled in (max 2 per search, filters respected, superseded targets swapped for their newer version). Each pulled-in chunk is marked `is_cross_ref` with `referenced_from` and `ref_reason`. |
| **Plausible mis-citations** | The text is right but the section number is wrong | The **Atomic Claim Verifier** decomposes the draft and checks each claim against its own citation. Mis-citations go back to the Answerer with the correct source; missing evidence goes to the Retriever with a repair query. |
| **Silent overclaiming** | An extra "obligation" appears with a real-looking citation | Two verification layers combine as *worst verdict wins*: deterministic rules plus an LLM judge. After `max_revisions=2`, unverified claims are **stripped or labelled**, so none reach the user silently. |
| **Answering out of scope** | GST or income-tax questions get confident labour-law answers | The planner marks them out of scope and the pipeline abstains (abstention accuracy is measured). |

## Architecture

```mermaid
flowchart LR
    Q([User question]) --> P[Query Planner & Decomposer<br/>state · headcount · wage · tenure<br/>SubQuery per topic×act + CalcRequests]
    P --> R[Retriever Agent<br/>tool: hybrid_search]
    subgraph HR[Hybrid retrieval]
      direction TB
      B[BM25<br/>section-aware tokens] --> F[RRF fusion k=60]
      D[Dense FAISS<br/>hash / OpenAI / Ollama / ST] --> F
      F --> M[Metadata filters<br/>act · section · state · date range · include_superseded]
      M --> XR[1-hop cross-ref expansion<br/>reference graph · max 2 chunks · no chains]
      XR --> PA[Precedence & Conflict Annotator<br/>SUPERSEDED · CENTRAL_STATE_OVERLAP · CENTRAL_RULES_SCOPE · DRAFT_RULES]
    end
    R <--> HR
    R --> E[(Evidence pack<br/>Act / Section / State / Date / Status)]
    E --> A[Compliance Answerer<br/>tool: statutory_calculator]
    A --> V{Atomic Claim Verifier<br/>rules + LLM judge}
    V -- "UNSUPPORTED: missing evidence<br/>repair_query" --> R
    V -- "overclaim / mis-cite / stale / wrong number<br/>fix_instruction" --> A
    V -- "all SUPPORTED/PARTIAL<br/>or budget spent → strip/label" --> O([Final cited ComplianceAnswer<br/>Central vs State · calculations · caveats · trace])

    N([New notification / circular]) --> X[Diff-Aware Obligation Extractor]
    X <-- "per-clause retrieval incl. superseded" --> HR
    X --> J([ObligationExtraction JSON<br/>what_changed · applies_to · deadline · penalty · action_items])
```

* **Explicit, bounded orchestration.** The pipeline is a Python state machine over real `autogen_agentchat.AssistantAgent`s, not free-form GroupChat. Each hop is bounded (`max_revisions=2`, `max_tool_iterations=2`), logged to a `trace`, and reproducible.
* **Bounded GraphRAG, not a graph walk.** Only search-ranked chunks are expanded, and expanded chunks are never expanded again, so chains and cycles are impossible by construction. `MAX_CROSS_REF_HOPS = 1` is enforced in code, and a search may add at most `max_cross_refs` (default 2) chunks. Multi-hop walks over a statute pull in half the Act and dilute RRF precision.
* **Evidence never passes through LLM prose.** The `hybrid_search` tool writes retrieved chunks directly into the evidence pack, so the model cannot paraphrase or invent evidence. It can only cite it.
* **Provider injection.** `LCC_LLM_PROVIDER=mock|openai|anthropic|gemini|ollama`. The `mock` provider is a real `autogen_core` `ChatCompletionClient` that emits genuine tool calls from deterministic heuristics. The whole multi-agent system, including tool calls and the revision loop, therefore runs in CI with no network.

## Quickstart

```bash
git clone https://github.com/saumyak0405/labour-compliance-copilot && cd labour-compliance-copilot
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add [ui] / [anthropic] / [ollama] / [pdf] / [st] as needed

lcc ingest                          # 61 chunks · 7 acts/sources · 8 superseded · 7 cross-reference edges
lcc ask "We have 45 employees in Noida. What are the working-hour and overtime limits, and do we need to register?" --trace
lcc ask "Calculate gratuity for last drawn wages Rs 40,000 per month and 7 years 8 months of service"
lcc ask "How much must an employer contribute to the worker re-skilling fund?" --trace   # shows the cross-reference table
lcc ask "How much must an employer contribute to the worker re-skilling fund?" --no-xref   # ablation: no expansion
lcc extract data/samples/up_se_amendment_2025_summary.txt      # diff vs 1962 text
lcc extract data/samples/HYPOTHETICAL_esic_wage_ceiling_2027.txt
lcc eval                            # 30-question benchmark → eval/results.json
pytest                              # 96 tests, fully offline, ~4s
```

### Web UI (optional)

```bash
pip install -e ".[ui]"
lcc ingest
streamlit run app.py                # opens http://localhost:8501
```

The Streamlit app is a thin layer over the same `CompliancePipeline`, `ObligationExtractor`, `statutory_calculator` and `eval/results.json` the CLI uses. Its tabs: **Ask** (answer, claim-by-claim verdicts for the first draft and the final answer, removed claims, flags, 🔗 cross-reference table, trace, evidence with cross-ref badges), **Obligation extractor**, **Calculator**, **Benchmark** and **Corpus browser**. It runs offline with the `mock` provider; if the index hasn't been built it says so and offers a one-click build.

Real models: `cp .env.example .env`, set `LCC_LLM_PROVIDER=openai` (or `anthropic`, `gemini`, `ollama`) and the API key, then run the same commands. Use `--fault-rate` only with `mock`.

## Evaluation (`eval/`)

`eval/qa_dataset.json` has 30 questions: 8 single-statute lookups (all four Codes), 7 Central-vs-UP cross-jurisdiction questions, 8 numeric threshold questions (EPF / ESIC / gratuity / bonus / overtime / applicability), 4 superseded-rule traps and 3 out-of-scope questions. Each one has gold `[act, section]` citations, expected key facts, and `must_not_cite` superseded provisions.

| Metric (provider = `mock`, n = 30) | Baseline (first draft, no verifier) | Verified loop |
|---|---|---|
| Atomic claim faithfulness (SUPPORTED / all claims) | 85.7% | **100.0%** |
| Unsupported / conflicting claims | 18 | **0** |
| Citation precision (grounded in evidence and verified) | — | 100.0% |
| Citation recall (gold sections cited) | — | 97.5% |
| Abstention accuracy (out-of-scope) | — | 100.0% |
| False abstention rate (answerable questions) | — | 0.0% |
| Stale (superseded) citation rate | — | 0.0% |
| Key-fact recall | — | 97.2% |
| Avg. revision rounds | 0 | 0.57 |

> **How to read these numbers.** With the offline `mock` provider, the first draft is generated extractively. A deterministic fault injector (`--fault-rate 0.6`) then plants realistic LLM errors: mis-citation, stale superseded rule, numeric drift and an invented obligation. This exercises and measures the verifier loop (17 planted faults producing 18 unsupported claims, all 18 repaired). The mock judge shares heuristics with the rule layer, so the post-verification 100% demonstrates the plumbing works. It is **not** a claim about model quality. For a real benchmark run `python -m eval.run_eval --provider openai --fault-rate 0`. The same metrics are computed on organic errors, and the baseline column becomes the raw LLM draft.

## Diff-aware Obligation Extractor

`lcc extract <notification>` does three things:
1. It retrieves related clauses, including superseded ones, for the whole notice, then again **per clause**, so each changed figure is compared with its own prior rule.
2. It extracts `title / issuing_authority / effective_date / state / applies_to / deadline / penalty / citations / action_items`.
3. It emits `what_changed` with the previous value and the prior citation.

On the real UP 2025 amendment summary it reports:

| Aspect | Previous (1962/1976 text) | New (w.e.f. 19-11-2025) |
|---|---|---|
| Maximum daily working hours | 8 | 9 |
| Daily hours incl. overtime | 10 | 11 |
| Overtime cap per quarter | 50 | 144 |
| Fine — first / subsequent offence | Rs 100 / Rs 500 | Rs 2,000 / Rs 10,000 |

## Repository layout

```
data/            corpus fixtures (4 Codes, UP S&E Act 1962 + 2025 amendment, EPFO/ESIC) + samples/
src/lcc/
  schemas.py     Pydantic v2 models: Chunk, SubQuery, RetrievedChunk, ClaimCheck, VerificationReport,
                 ComplianceAnswer, ObligationExtraction, EvalReport, ...
  ingest/        Markdown / HTML / PDF loaders → hierarchical chunks (doc → section → sub-chunk)
  retrieval/     section-aware tokenizer, BM25, embedders, FAISS store, hybrid RRF + precedence annotator,
                 xref.py: citation parser + reference graph for bounded 1-hop cross-reference expansion
  tools/         calculators.py: deterministic statutory_calculator
  agents/        prompts + deterministic planner / answerer / verifier / extractor heuristics
  providers/     factory (OpenAI, Anthropic, Gemini, Ollama) + offline DeterministicMockClient
  pipeline.py    bounded AutoGen orchestration with verifier loop and trace
  extractor.py   diff-aware Obligation Extractor agent
  cli.py         lcc ingest | ask | extract | eval
app.py           Streamlit UI (optional [ui] extra), calls the same pipeline
eval/            qa_dataset.json, run_eval.py, results.json
tests/           96 offline tests (ingest + UP-amendment fact locks, retrieval, cross-references, calculators,
                 planner, verifier, pipeline, eval, headless Streamlit)
scripts/         record_demo.sh (vhs / asciinema+agg), render_demo_gif.py (no-dependency fallback)
```

## Limitations and roadmap
- The corpus is **abridged and paraphrased** (see `data/DATA_NOTICE.md`). It is for engineering demonstration, not legal advice. Production use needs official gazette ingestion (the PDF loader is ready).
- The UP Act is the only state law included, and UP's own rules under the Labour Codes are not in the corpus yet. Answers say so (`CENTRAL_RULES_SCOPE`) rather than assuming the 8 May 2026 Central Rules apply to every establishment. Other states get a caveat that they are not covered.
- Cross-references are resolved from explicit citations only (`Section N`, `Section N of the <Act>, YYYY`, `Rule N`, `G.S.R./S.O. … (E)`). References to acts outside the corpus (e.g. the Factories Act, 1948) are recorded as unresolved, not guessed.
- Next steps: typed edges from the amendment history ("amended by", "notified under") so the graph also explains *why* a rule changed; a calibrated LLM judge (agreement with human labels); state-wise minimum-wage tables; and real-model benchmark runs.

---
Built by **Saumya Khubchandani** · MIT License · *Not legal advice; verify against official gazette text.*
