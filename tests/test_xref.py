"""Cross-reference parsing, reference graph and bounded 1-hop expansion."""
import pytest
from conftest import run

from lcc.extractor import ObligationExtractor
from lcc.pipeline import CompliancePipeline, assemble_evidence
from lcc.providers.mock import DeterministicMockClient, MockSettings
from lcc.retrieval.hybrid import MAX_CROSS_REF_HOPS, HybridRetriever
from lcc.retrieval.xref import ReferenceGraph, extract_refs
from lcc.schemas import Chunk, MetadataFilter, RetrievedChunk

UP = "Uttar Pradesh Dookan Aur Vanijya Adhishthan Adhiniyam, 1962"
IRC = "Industrial Relations Code, 2020"


# ----------------------------------------------------------------------------- parsing
@pytest.mark.parametrize("text,expected", [
    ("minimum bonus payable under Section 26, the employer", [("section", "Section 26", None)]),
    ("offences under Section 20(1), or where", [("section", "Section 20(1)", None)]),
    ("as per Section 53 of the Code on Social Security, 2020 and",
     [("section", "Section 53", "Code on Social Security, 2020")]),
    ("under Section 27 of the Occupational Safety, Health and Working Conditions Code, 2020",
     [("section", "Section 27", "Occupational Safety, Health and Working Conditions Code, 2020")]),
    ("registration under Section 4-C", [("section", "Section 4-C", None)]),
    ("Rule 5 of the Code on Wages (Central) Rules, 2026", [("rule", "Rule 5", "Code on Wages (Central) Rules, 2026")]),
    ("Notification G.S.R. 609(E) dated", [("notification", "G.S.R.609(E)", None)]),
    ("no statutory reference here at all", []),
])
def test_extract_refs(text, expected):
    assert [(r.kind, r.ref, r.act) for r in extract_refs(text)] == expected


def test_clause_reference_resolves_to_its_section():
    refs = extract_refs("as defined in clause (b) of section 2")
    assert ("clause", "Section 2") in [(r.kind, r.ref) for r in refs]


def test_duplicate_references_in_one_text_are_collapsed():
    assert len(extract_refs("Section 70 ... Section 70 ... section 70")) == 1


# ----------------------------------------------------------------------------- graph on the real corpus
def test_corpus_reference_graph(retriever):
    g = retriever.graph
    pairs = {(e.source_chunk_id, e.target_chunk_id) for es in g.out_edges.values() for e in es}
    assert ("cow2019::section-31", "cow2019::section-26") in pairs
    assert ("irc2020::section-83", "irc2020::section-70") in pairs
    assert ("ssc2020::section-54", "ssc2020::section-53") in pairs
    # 'Section 20(1)' falls back to the parent provision 'Section 20'
    assert ("upse1962::notice-for-improvement-as-amended-2025", "upse1962::section-20") in pairs
    assert not g.unresolved
    assert all(e.source_chunk_id != e.target_chunk_id for es in g.out_edges.values() for e in es)
    assert [e.source_chunk_id for e in g.referenced_by("irc2020::section-70")] == ["irc2020::section-83"]


def test_ingest_meta_reports_edge_count(tmp_path):
    from lcc.index import ingest

    assert ingest(index_dir=tmp_path)["cross_ref_edges"] >= 7


# ----------------------------------------------------------------------------- synthetic corpus for expansion rules
def _c(cid, section, text, act="Demo Act, 2024", status="active", date="2024-01-01", sup=None, state="Central"):
    return Chunk(chunk_id=cid, text=text, act=act, section=section, status=status, date=date,
                 supersedes_ref=sup, state=state)


@pytest.fixture()
def demo():
    chunks = [
        _c("a", "Section 1", "Zebra stripes penalty applies to offences under Section 2 and Section 3 and Section 4."),
        _c("b", "Section 2", "Giraffe neck measurement rules. See Section 1 and Section 5."),
        _c("c", "Section 3", "Hippo river registration within ninety days."),
        _c("d", "Section 4", "Rhino horn licence fee schedule."),
        _c("e", "Section 5", "Lion pride counting duty, cites Section 6."),
        _c("f", "Section 6", "Elephant memory archive."),
        # the citation names "Section 7"; its exact match is superseded by "Section 7 (as amended)"
        _c("old", "Section 7", "Kangaroo pouch old rule.", status="superseded", date="2000-01-01"),
        _c("new", "Section 7 (as amended)", "Kangaroo pouch current rule.", sup="Section 7"),
        _c("x", "Section 9", "Wombat burrow duty under Section 7 and Section 1 of the Other Act, 2020."),
        _c("o1", "Section 1", "Platypus bill other statute.", act="Other Act, 2020"),
    ]
    return HybridRetriever(chunks)


def ids(res):
    return [h.chunk.chunk_id for h in res.chunks]


def test_one_hop_adds_referenced_chunk_with_provenance(demo):
    res = demo.search("zebra stripes penalty", top_k=1, max_cross_refs=3)
    assert ids(res)[0] == "a"
    x = [h for h in res.chunks if h.is_cross_ref]
    assert {h.chunk.chunk_id for h in x} == {"b", "c", "d"}
    assert all(h.referenced_from == ["a"] and "cites" in h.ref_reason and h.rrf_score == 0.0 for h in x)
    assert {(e.source_chunk_id, e.target_chunk_id) for e in res.cross_ref_edges} == {("a", "b"), ("a", "c"), ("a", "d")}


def test_expansion_is_capped(demo):
    res = demo.search("zebra stripes penalty", top_k=1, max_cross_refs=2)
    assert sum(h.is_cross_ref for h in res.chunks) == 2
    assert ids(res)[1:] == ["b", "c"]  # deterministic: citation order


def test_strictly_one_hop_no_chains(demo):
    # a -> b -> e -> f : only b (1 hop) may be added, never e or f
    res = demo.search("zebra stripes penalty", top_k=1, max_cross_refs=5)
    assert "e" not in ids(res) and "f" not in ids(res)


def test_cycles_and_duplicates_avoided(demo):
    # a <-> b cite each other; when both are search hits nothing is duplicated
    res = demo.search("zebra stripes giraffe neck", top_k=2, max_cross_refs=5)
    assert len(ids(res)) == len(set(ids(res)))
    assert ids(res)[:2] == ["a", "b"] or set(ids(res)[:2]) == {"a", "b"}
    assert not any(h.is_cross_ref and h.chunk.chunk_id in ("a", "b") for h in res.chunks)


def test_superseded_target_swapped_for_newer_version(demo):
    res = demo.search("wombat burrow duty", top_k=1, max_cross_refs=3)
    got = {h.chunk.chunk_id: h for h in res.chunks if h.is_cross_ref}
    assert "old" not in got and "new" in got
    assert "superseded; using newer Section 7 (as amended)" in got["new"].ref_reason
    # the edge is reported against the version actually in the evidence
    assert ("x", "new") in {(e.source_chunk_id, e.target_chunk_id) for e in res.cross_ref_edges}


def test_superseded_target_kept_when_explicitly_requested(demo):
    res = demo.search("wombat burrow duty", MetadataFilter(include_superseded=True), top_k=1, max_cross_refs=3)
    assert "old" in [h.chunk.chunk_id for h in res.chunks if h.is_cross_ref]


def test_metadata_filters_respected_by_expansion(demo):
    res = demo.search("wombat burrow duty", top_k=1, max_cross_refs=3)
    assert "o1" in ids(res)  # cross-act reference resolves to the other act
    res = demo.search("wombat burrow duty", MetadataFilter(act="Demo Act"), top_k=1, max_cross_refs=3)
    assert "o1" not in ids(res)


def test_expansion_can_be_disabled_and_hops_are_bounded(demo):
    assert not any(h.is_cross_ref for h in demo.search("zebra stripes", top_k=1, expand_cross_refs=False).chunks)
    assert not any(h.is_cross_ref for h in demo.search("zebra stripes", top_k=1, cross_ref_hops=0).chunks)
    with pytest.raises(ValueError):
        demo.search("zebra stripes", top_k=1, cross_ref_hops=MAX_CROSS_REF_HOPS + 1)


def test_graph_unresolved_external_act():
    g = ReferenceGraph([_c("z", "Section 1", "as defined in Section 2(8) of the Factories Act, 1948")])
    assert g.n_edges == 0 and g.unresolved[0][1].act == "Factories Act, 1948"


def test_evidence_prefers_search_hit_over_cross_ref_and_merges_provenance(demo):
    c = demo.by_id["c"]
    xr1 = RetrievedChunk(chunk=c, rrf_score=0.0, is_cross_ref=True, referenced_from=["a"], ref_reason="r1")
    xr2 = RetrievedChunk(chunk=c, rrf_score=0.0, is_cross_ref=True, referenced_from=["x"], ref_reason="r2")
    assert assemble_evidence([xr1, xr2], []).chunks[0].referenced_from == ["a", "x"]
    direct = RetrievedChunk(chunk=c, rrf_score=0.03)
    assert assemble_evidence([xr1, direct], []).chunks[0].is_cross_ref is False


# ----------------------------------------------------------------------------- pipeline + extractor integration
def test_pipeline_records_cross_refs_in_answer_and_trace(retriever):
    client = DeterministicMockClient(corpus=retriever.chunks, settings=MockSettings(fault_rate=0.0))
    ans = run(CompliancePipeline(retriever, client).ask(
        "How much must an employer contribute to the worker re-skilling fund for a retrenched worker?"))
    assert ans.verification.approved
    assert ans.cross_ref_edges
    assert set(ans.cross_ref_chunk_ids) <= set(ans.evidence_chunk_ids)
    retrieve = next(t for t in ans.trace if t.step == "retrieve")
    assert "xref_1hop=" in retrieve.detail and "reference edge" in retrieve.detail


def test_pipeline_without_expansion_has_no_cross_ref_chunks(retriever):
    client = DeterministicMockClient(corpus=retriever.chunks, settings=MockSettings(fault_rate=0.0))
    ans = run(CompliancePipeline(retriever, client, expand_cross_refs=False).ask(
        "How much must an employer contribute to the worker re-skilling fund?"))
    assert ans.cross_ref_chunk_ids == []


def test_extractor_reports_related_cross_refs(retriever):
    ex = ObligationExtractor(retriever, DeterministicMockClient(corpus=retriever.chunks))
    out = run(ex.extract(open("data/samples/up_se_amendment_2025_summary.txt").read()))
    pairs = {(e.source_chunk_id, e.target_chunk_id) for e in out.related_cross_refs}
    assert ("upse1962::notice-for-improvement-as-amended-2025", "upse1962::section-20") in pairs
    assert ex.trace and "reference edge" in ex.trace[0].detail
    # diffing results unchanged by expansion
    ch = {c.aspect: (c.previous_value, c.new_value) for c in out.what_changed}
    assert ch["Overtime cap per quarter"] == ("50", "144")
