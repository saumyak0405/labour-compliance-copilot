"""CLI: lcc ingest | ask | extract | eval"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from lcc.index import DEFAULT_DATA, DEFAULT_INDEX, ingest as do_ingest, load_retriever
from lcc.providers.factory import build_model_client
from lcc.providers.mock import MockSettings

load_dotenv()
app = typer.Typer(add_completion=False, help="Indian Labour Compliance Copilot (AutoGen multi-agent)")
console = Console()


def _quiet(verbose: bool) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(message)s", stream=sys.stderr)
    for name in ("autogen_core", "autogen_agentchat", "autogen_core.events", "httpx"):
        logging.getLogger(name).setLevel(logging.WARNING)
    if verbose:
        logging.getLogger("lcc").setLevel(logging.INFO)


@app.command()
def ingest(data_dir: Path = DEFAULT_DATA, index_dir: Path = DEFAULT_INDEX,
           embeddings: Optional[str] = typer.Option(None, help="hash | openai | ollama | sentence-transformers")):
    """Parse the corpus into chunks and build the hybrid index."""
    meta = do_ingest(data_dir, index_dir, embeddings)
    t = Table(title="Index built")
    for k, v in meta.items():
        t.add_row(k, "\n".join(v) if isinstance(v, list) else str(v))
    console.print(t)


@app.command()
def ask(question: str,
        provider: Optional[str] = typer.Option(None, help="mock | openai | anthropic | gemini | ollama"),
        model: Optional[str] = None, max_revisions: int = 2,
        policy: str = typer.Option("strip", help="strip | label unverified claims"),
        as_json: bool = typer.Option(False, "--json"), trace: bool = False, verbose: bool = False,
        fault_rate: float = typer.Option(0.0, help="mock only: inject first-draft faults to exercise the verifier"),
        xref: bool = typer.Option(True, "--xref/--no-xref", help="1-hop statutory cross-reference expansion"),
        max_xref: int = typer.Option(2, help="max extra chunks per search pulled in via cross-references")):
    """Answer a compliance question with cited, claim-verified output."""
    _quiet(verbose)
    from lcc.pipeline import CompliancePipeline

    r = load_retriever()
    client = build_model_client(provider, model, corpus=r.chunks, mock_settings=MockSettings(fault_rate=fault_rate))
    ans = asyncio.run(CompliancePipeline(r, client, max_revisions=max_revisions, unverified_policy=policy,
                                         expand_cross_refs=xref, max_cross_refs=max_xref).ask(question))
    if as_json:
        print(ans.model_dump_json(indent=2))
        return
    console.print(Panel(Markdown(ans.answer_markdown), title="Compliance answer", border_style="green"))
    if trace:
        t = Table(title="Execution trace")
        for col in ("round", "agent", "step", "detail", "ms"):
            t.add_column(col)
        for ev in ans.trace:
            t.add_row(str(ev.round), ev.agent, ev.step, ev.detail, f"{ev.duration_ms:.0f}")
        console.print(t)
        if ans.cross_ref_edges:
            x = Table(title="Cross-references (1 hop)")
            for col in ("cited by", "reference", "target", "pulled in by xref"):
                x.add_column(col)
            for e in ans.cross_ref_edges:
                src, tgt = r.by_id[e.source_chunk_id], r.by_id[e.target_chunk_id]
                x.add_row(src.section, e.ref_text, f"{tgt.act[:32]}, {tgt.section}",
                          "yes" if e.target_chunk_id in ans.cross_ref_chunk_ids else "already retrieved")
            console.print(x)
        if ans.baseline_verification and ans.revisions_used:
            console.print(f"[yellow]Verifier loop: first draft had "
                          f"{ans.baseline_verification.count('UNSUPPORTED') + ans.baseline_verification.count('CONFLICTING')}"
                          f" unsupported/conflicting claim(s); fixed in {ans.revisions_used} revision(s); "
                          f"{len(ans.removed_claims)} removed.[/yellow]")


@app.command()
def extract(path: Path, provider: Optional[str] = None, model: Optional[str] = None, verbose: bool = False,
            xref: bool = typer.Option(True, "--xref/--no-xref", help="1-hop cross-reference expansion")):
    """Extract obligations from a new notification and diff them against the corpus."""
    _quiet(verbose)
    from lcc.extractor import ObligationExtractor

    r = load_retriever()
    client = build_model_client(provider, model, corpus=r.chunks)
    out = asyncio.run(ObligationExtractor(r, client, expand_cross_refs=xref).extract(path.read_text(encoding="utf-8")))
    t = Table(title=f"What changed — {out.title[:70]}")
    for col in ("aspect", "previous", "new", "prior rule"):
        t.add_column(col)
    for c in out.what_changed:
        t.add_row(c.aspect, c.previous_value or "—", c.new_value,
                  f"{c.prior_citation.section}" if c.prior_citation else "—")
    console.print(t)
    print(out.model_dump_json(indent=2))


@app.command("eval")
def run_eval_cmd(provider: Optional[str] = None, out: Path = Path("eval/results.json"),
                 fault_rate: float = 0.6, verbose: bool = False):
    """Run the 30-question benchmark (faithfulness, citations, abstention, verifier ablation)."""
    _quiet(verbose)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from eval.run_eval import main as eval_main

    report = asyncio.run(eval_main(provider=provider, out=out, fault_rate=fault_rate))
    console.print_json(json.dumps({k: v for k, v in report.model_dump().items() if k != "items"}))


if __name__ == "__main__":
    app()
