from pathlib import Path

from lcc.ingest.loaders import document_to_chunks, load_html, split_plain_text
from lcc.schemas import Chunk, norm_ref

CODES = {"Code on Wages, 2019", "Industrial Relations Code, 2020", "Code on Social Security, 2020",
         "Occupational Safety, Health and Working Conditions Code, 2020"}
UP = "Uttar Pradesh Dookan Aur Vanijya Adhishthan Adhiniyam, 1962"


def test_corpus_covers_all_sources(chunks):
    acts = {c.act for c in chunks}
    assert CODES <= acts
    assert UP in acts
    assert {"EPFO Circular", "ESIC Circular"} <= acts


def test_metadata_schema_and_status(chunks):
    assert all(isinstance(c, Chunk) for c in chunks)
    statuses = {c.status for c in chunks}
    assert {"active", "superseded"} <= statuses <= {"active", "superseded", "draft_rules"}
    up = [c for c in chunks if c.act == UP]
    assert all(c.state == "Uttar Pradesh" for c in up)
    assert all(c.state == "Central" for c in chunks if c.act in CODES)


def test_every_supersedes_ref_resolves_to_a_superseded_chunk(chunks):
    by_ref = {(norm_ref(c.act), norm_ref(c.section)): c for c in chunks}
    newer = [c for c in chunks if c.supersedes_ref]
    assert len(newer) >= 6
    for c in newer:
        old = by_ref[(norm_ref(c.act), norm_ref(c.supersedes_ref))]
        assert old.status == "superseded"
        assert old.date < c.date


def test_section_ids_parsed(chunks):
    secs = {(c.act, c.section) for c in chunks}
    assert ("Code on Social Security, 2020", "Section 2(88)") in secs
    assert (UP, "Section 4-C") in secs
    assert ("EPFO Circular", "Notification G.S.R. 609(E)") in secs


def test_html_loader(tmp_path: Path):
    p = tmp_path / "act.html"
    p.write_text("""<html><head><meta name="lcc:act" content="Demo Act, 2024"><meta name="lcc:state" content="Uttar Pradesh">
    <meta name="lcc:date" content="2024-01-01"></head><body><h2>Section 5 | Hours</h2><p>No worker shall work more than nine hours.</p>
    <h2>Section 6 | Leave</h2><p>Leave is earned at one day per twenty days.</p></body></html>""")
    chunks = document_to_chunks(load_html(p))
    assert [c.section for c in chunks] == ["Section 5", "Section 6"]
    assert chunks[0].act == "Demo Act, 2024" and chunks[0].state == "Uttar Pradesh"


def test_plain_text_splitter_for_pdfs():
    secs = split_plain_text("1. Short title. This Act may be called X.\n2. Definitions. In this Act wages means pay.\n")
    assert [s.section for s in secs] == ["Section 1", "Section 2"]


def test_long_sections_are_split_with_parent(tmp_path: Path):
    p = tmp_path / "long.md"
    body = " ".join(f"Sentence number {i} about wages and hours." for i in range(80))
    p.write_text(f"---\ndoc_id: longdoc\nact: Long Act\ndate: 2020-01-01\n---\n\n## Section 1 | Long\n{body}\n")
    from lcc.ingest.loaders import load_markdown

    chunks = document_to_chunks(load_markdown(p))
    assert len(chunks) > 1
    assert all(c.parent_id == "longdoc::section-1" for c in chunks)


def _text(chunks, act, section):
    return next(c.text for c in chunks if c.act == act and c.section == section)


def test_up_fixture_matches_2025_amendment(chunks):
    """Locks the UP S&E (Amendment) facts, effective 19 Nov 2025, to the fixture text."""
    s6 = _text(chunks, UP, "Section 6")
    for phrase in ("19 November 2025", "nine hours on any day", "forty-eight hours in any week",
                   "eleven hours on any day", "(144) hours in a quarter", "twice the rate of ordinary wages"):
        assert phrase in s6, phrase
    assert "twenty or more employees" in _text(chunks, UP, "Section 1")
    reg = _text(chunks, UP, "Section 4-C")
    assert "twenty or more employees" in reg and "within six months" in reg
    women = _text(chunks, UP, "Women night work (as amended 2025)")
    assert "between 7 pm and 6 am" in women and "written consent" in women and "transportation" in women
    notice = _text(chunks, UP, "Notice for improvement (as amended 2025)")
    assert "fifteen days" in notice and "Section 20(1)" in notice and "within five years" in notice
    pen = _text(chunks, UP, "Penalty provisions (as amended 2025)")
    assert "Rs 2,000" in pen and "Rs 10,000" in pen
    old = next(c for c in chunks if c.act == UP and c.section == "Section 6 (1962 text)")
    assert old.status == "superseded" and "eight hours" in old.text and "fifty hours in a quarter" in old.text


def test_central_rules_dates_and_scope(chunks):
    rules = [c for c in chunks if "(Central) Rules, 2026" in c.section]
    assert len(rules) == 2
    for c in rules:
        assert c.date == "2026-05-08" and c.status == "active"
        assert "appropriate government" in c.text  # no claim of uniform state rollout
    for c in chunks:  # Labour Codes themselves commence 21 Nov 2025
        if c.act in CODES and "Rules" not in c.section:
            assert c.date == "2025-11-21"
