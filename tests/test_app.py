"""Headless Streamlit tests (skipped unless the optional [ui] extra is installed)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from lcc.index import ingest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_missing_index_shows_clear_message(tmp_path, monkeypatch):
    monkeypatch.setenv("LCC_INDEX_DIR", str(tmp_path / "no_index"))
    monkeypatch.setenv("LCC_LLM_PROVIDER", "mock")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("lcc ingest" in w.value for w in at.warning)


def test_ask_runs_real_pipeline_offline(tmp_path, monkeypatch):
    idx = tmp_path / "idx"
    ingest(index_dir=idx)
    monkeypatch.setenv("LCC_INDEX_DIR", str(idx))
    monkeypatch.setenv("LCC_LLM_PROVIDER", "mock")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.text_area(key="question").input("Our UP shop employees can only work 8 hours a day, right?").run()
    at.button(key="ask").click().run()
    assert not at.exception
    md = " ".join(m.value for m in at.markdown)
    assert "nine hours" in md and "Verification" in md


def test_calculator_tab(tmp_path, monkeypatch):
    idx = tmp_path / "idx"
    ingest(index_dir=idx)
    monkeypatch.setenv("LCC_INDEX_DIR", str(idx))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.button(key="calc").click().run()
    assert not at.exception
    assert any("Mandatory PF coverage" in s.value for s in at.success)


def test_cross_reference_expander_shown(tmp_path, monkeypatch):
    idx = tmp_path / "idx"
    ingest(index_dir=idx)
    monkeypatch.setenv("LCC_INDEX_DIR", str(idx))
    monkeypatch.setenv("LCC_LLM_PROVIDER", "mock")
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_area(key="question").input("How much must an employer contribute to the worker re-skilling fund?").run()
    at.button(key="ask").click().run()
    assert not at.exception
    assert any("Cross-references (1 hop)" in e.label for e in at.expander)
