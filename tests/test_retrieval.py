from lcc.retrieval.bm25 import BM25Index
from lcc.retrieval.embeddings import HashingEmbedder
from lcc.retrieval.text import tokenize
from lcc.schemas import MetadataFilter

UP = "Uttar Pradesh Dookan Aur Vanijya Adhishthan Adhiniyam, 1962"


def test_tokenizer_keeps_statutory_ids():
    toks = tokenize("Section 2(88) and Section 4-C, Notification G.S.R. 609(E), Rs 15,000")
    assert "2(88)" in toks and "section_2(88)" in toks
    assert "4-c" in toks and "609(e)" in toks and "15000" in toks


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(dim=64)
    a, b = e.embed(["overtime wages twice"]), e.embed(["overtime wages twice"])
    assert (a == b).all()
    assert abs(float((a[0] ** 2).sum()) - 1.0) < 1e-5


def test_bm25_prefers_exact_terms():
    idx = BM25Index(["gratuity fifteen days wages", "overtime twice the rate", "maternity benefit weeks"])
    s = idx.scores("gratuity")
    assert s[0] > 0 and s[1] == 0


def test_exact_section_lookup_ranks_first(retriever):
    res = retriever.search("Section 18 deductions", top_k=3)
    assert res.chunks[0].chunk.section == "Section 18"
    res = retriever.search("Notification G.S.R. 609(E)", top_k=3)
    assert res.chunks[0].chunk.section == "Notification G.S.R. 609(E)"


def test_rrf_fuses_both_rankers(retriever):
    top = retriever.search("gratuity fifteen days wages five years", top_k=1).chunks[0]
    assert top.chunk.section == "Section 53" and top.bm25_rank == 1 and top.dense_rank == 1
    assert abs(top.rrf_score - 2 / 61) < 1e-6


def test_metadata_filters(retriever):
    res = retriever.search("working hours", MetadataFilter(act=UP, state="Uttar Pradesh"), top_k=5)
    assert res.chunks and all(c.chunk.act == UP for c in res.chunks)
    res = retriever.search("wage ceiling", MetadataFilter(date_to="2015-01-01", include_superseded=True), top_k=10)
    assert all(c.chunk.date <= "2015-01-01" for c in res.chunks)
    res = retriever.search("wage ceiling", MetadataFilter(date_from="2017-01-01"), top_k=10)
    assert all(c.chunk.date >= "2017-01-01" for c in res.chunks)


def test_superseded_excluded_by_default_and_flagged(retriever):
    res = retriever.search("ESIC wage ceiling coverage Rs 15,000", top_k=3)
    assert all(c.chunk.status != "superseded" for c in res.chunks)
    flags = [f for f in res.flags if f.kind == "SUPERSEDED_EXCLUDED"]
    assert any("01.05.2010" in f.message and "01.01.2017" in f.message for f in flags)
    assert any(c.chunk.section == "ESIC Wage Ceiling Notification (w.e.f. 01.01.2017)" for c in res.chunks)


def test_include_superseded_returns_history(retriever):
    res = retriever.search("UP hours of work overtime fifty hours quarter 1962", MetadataFilter(include_superseded=True), top_k=5)
    assert any(c.chunk.section == "Section 6 (1962 text)" for c in res.chunks)
    assert any(f.kind == "SUPERSEDED_IN_EVIDENCE" for f in res.flags)


def test_central_state_overlap_and_central_rules_scope_flags(retriever):
    res = retriever.search("maximum working hours per week overtime shop Uttar Pradesh",
                           MetadataFilter(state="Uttar Pradesh"), top_k=5)
    kinds = {f.kind for f in res.flags}
    assert "CENTRAL_STATE_OVERLAP" in kinds
    assert "CENTRAL_RULES_SCOPE" in kinds
    msg = next(f.message for f in res.flags if f.kind == "CENTRAL_RULES_SCOPE")
    assert "8 May 2026" in msg and "vary by state" in msg


def test_draft_rules_flag():
    from lcc.retrieval.hybrid import annotate_precedence
    from lcc.schemas import Chunk, RetrievedChunk

    c = Chunk(chunk_id="x", text="draft", act="Demo Code", section="Rule 1", date="2026-01-01", status="draft_rules")
    assert [f.kind for f in annotate_precedence([RetrievedChunk(chunk=c, rrf_score=0.1)])] == ["DRAFT_RULES"]


def test_draft_central_rules_superseded_by_final(retriever):
    res = retriever.search("OSH central rules weekly hours draft", MetadataFilter(include_superseded=False), top_k=5)
    assert all(h.chunk.section != "OSH Draft Central Rules (2025)" for h in res.chunks)
    newer = retriever.newer_version(retriever.lookup("Occupational Safety, Health and Working Conditions Code, 2020",
                                                     "OSH Draft Central Rules (2025)"))
    assert newer.section == "OSH (Central) Rules, 2026"
