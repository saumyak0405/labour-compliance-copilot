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
    assert statuses == {"active", "superseded", "draft_rules"}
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
