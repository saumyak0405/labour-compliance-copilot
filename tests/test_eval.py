import json
from pathlib import Path

from conftest import run

from eval.run_eval import DATASET, main


def test_dataset_shape():
    data = json.loads(DATASET.read_text())
    assert len(data) == 30
    cats = {d["category"] for d in data}
    assert cats == {"single_statute", "cross_jurisdiction", "numeric", "superseded_trap", "out_of_scope"}
    assert all(d["gold_citations"] for d in data if d["answerable"])


def test_eval_runs_offline_and_metrics_are_sane(tmp_path: Path):
    rep = run(main(provider="mock", out=tmp_path / "r.json", fault_rate=0.6))
    assert rep.n_questions == 30
    for v in (rep.faithfulness, rep.citation_precision, rep.citation_recall, rep.abstention_accuracy):
        assert 0.0 <= v <= 1.0
    assert rep.verified_unsupported_claims <= rep.baseline_unsupported_claims
    assert rep.abstention_accuracy == 1.0
    saved = json.loads((tmp_path / "r.json").read_text())
    assert saved["extra"]["stale_citation_rate"] == 0.0
