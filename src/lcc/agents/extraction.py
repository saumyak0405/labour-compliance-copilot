"""Deterministic obligation extraction + diff against prior rules in the corpus.
Used directly offline and as hints/fallback for the LLM extractor."""
from __future__ import annotations

import re
from datetime import datetime

from lcc.retrieval.text import content_terms, split_sentences
from lcc.schemas import ChangeItem, Chunk, Citation, ObligationExtraction

MONTHS = "january february march april may june july august september october november december".split()
AUTHORITIES = [
    ("employees' state insurance", "Employees' State Insurance Corporation"),
    ("esic", "Employees' State Insurance Corporation"),
    ("provident fund", "Employees' Provident Fund Organisation"),
    ("epfo", "Employees' Provident Fund Organisation"),
    ("labour department, government of uttar pradesh", "Labour Department, Government of Uttar Pradesh"),
    ("uttar pradesh", "Government of Uttar Pradesh"),
    ("ministry of labour", "Ministry of Labour and Employment"),
    ("central government", "Central Government"),
]
# aspect -> (required keyword, value regex)
ASPECTS = {
    "ESI wage ceiling": ("wage ceiling", r"rs\s*([\d,]+)\)?\s*per month(?! for persons)"),
    "ESI wage ceiling (persons with disability)": ("disability", r"rs\s*([\d,]+)\)?\s*per month for persons with disability"),
    "Applicability threshold (employees)": ("or more employees", r"(\d+|twenty|ten|fifty)\s+or\s+more\s+employees"),
    "Registration window": ("registration", r"within\s+(\w+)\s+months"),
    "Maximum daily working hours": ("hours on any day", r"more than\s+(\w+)\s+hours on any day"),
    "Daily hours including overtime": ("including overtime", r"not exceed\s+(\w+)\s+hours on any day"),
    "Overtime cap per quarter": ("quarter", r"\((\d+)\)\s+hours in a quarter|(\d+)\s+hours in a quarter|([\w-]+)\s+hours in a quarter"),
    "Fine for first offence": ("first offence", r"rs\s*([\d,]+)\)?\s*for a first offence|first offence[^.]*?rs\s*([\d,]+)"),
    "Fine for subsequent offence": ("subsequent offence", r"rs\s*([\d,]+)\)?\s*for each subsequent offence|subsequent offence[^.]*?to\s+rs\s*([\d,]+)"),
    "Women night-work window": ("women", r"between\s+(\d+\s*pm\s+and\s+\d+\s*am)"),
    "Improvement notice period": ("improvement", r"(\w+)\s+days to comply"),
}
TOPIC_TERMS = {"esi", "insurance", "provident", "pension", "shop", "shops", "commercial", "uttar", "pradesh",
               "women", "overtime", "registration", "offence", "inspector"}
WORDNUM = {"six": "6", "three": "3", "nine": "9", "eight": "8", "eleven": "11", "ten": "10", "twenty": "20",
           "fifty": "50", "fifteen": "15", "one hundred and forty-four": "144", "hundred": "144"}


def _norm_val(v: str) -> str:
    v = v.strip().lower().replace(",", "")
    v = re.sub(r"\s*\((\d+)\)", "", v)
    return WORDNUM.get(v, v)


def parse_date(text: str) -> str | None:
    t = text.lower()
    m = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(MONTHS) + r"),?\s+(\d{4})", t)
    if m:
        return datetime(int(m.group(3)), MONTHS.index(m.group(2)) + 1, int(m.group(1))).date().isoformat()
    m = re.search(r"(\d{2})[./-](\d{2})[./-](\d{4})", t)
    if m:
        return datetime(int(m.group(3)), int(m.group(2)), int(m.group(1))).date().isoformat()
    m = re.search(r"(\d{4}-\d{2}-\d{2})", t)
    return m.group(1) if m else None


def clean_text(text: str) -> str:
    """Join list-style notifications into sentences ("3. No adult..." -> "No adult...")."""
    lines = [re.sub(r"^\s*(?:\d+[.)]|[-*•])\s+", "", ln).strip() for ln in text.splitlines()]
    return " ".join(ln if ln.endswith((".", ":", ";")) else ln + "." for ln in lines if ln)


def find_aspect_matches(text: str) -> list[tuple[str, str, str]]:
    """All (aspect, normalised value, sentence) matches in a text."""
    out = []
    for sent in split_sentences(text) or [text]:
        sl = sent.lower().replace("₹", "rs ")
        for aspect, (kw, pat) in ASPECTS.items():
            if kw not in sl:
                continue
            m = re.search(pat, sl)
            if m:
                out.append((aspect, _norm_val(next(g for g in m.groups() if g)), sent))
    if "esi" not in text.lower() and "state insurance" not in text.lower():
        out = [x for x in out if not x[0].startswith("ESI")]
    return out


def find_aspects(text: str) -> dict[str, tuple[str, str]]:
    """aspect -> (normalised value, first sentence it came from)."""
    found: dict[str, tuple[str, str]] = {}
    for aspect, val, sent in find_aspect_matches(text):
        found.setdefault(aspect, (val, sent))
    return found


def _best_prior(aspect: str, new_sentence: str, doc_terms: set[str], related: list[Chunk],
                status: str | None = None):
    best = None
    ns = content_terms(new_sentence)
    for c in related:
        if status and c.status != status:
            continue
        for a, val, sent in find_aspect_matches(c.text):
            if a != aspect:
                continue
            st = content_terms(sent)
            score = len(st & ns) + 3 * len(st & doc_terms & TOPIC_TERMS) + (2 if c.status == "active" else 0)
            key = (score, c.date)
            if best is None or key > best[0]:
                best = (key, val, c)
    return (best[1], best[2]) if best else (None, None)


def _sentences_with(text: str, words: list[str]) -> list[str]:
    return [s for s in split_sentences(text) if any(w in s.lower() for w in words)]


def extract_obligations(text: str, related: list[Chunk], search_fn=None) -> ObligationExtraction:
    """`search_fn(sentence) -> list[Chunk]` enables per-clause retrieval of prior rules (diff-aware)."""
    raw = text
    text = clean_text(text)
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    body_lines = [ln for ln in lines if not ln.upper().startswith("SYNTHETIC")]
    title = next((ln for ln in body_lines if re.search(r"notification|amendment|circular|adhiniyam|rules", ln, re.I)),
                 body_lines[0] if body_lines else "Untitled")
    tl = text.lower()
    authority = next((name for key, name in AUTHORITIES if key in tl), "Unknown")
    eff = None
    for pat in [r"with effect from[^.]*", r"w\.e\.f\.[^.]*", r"come[s]? into force[^.]*", r"effective from[^.]*"]:
        m = re.search(pat, text, re.I)
        if m and (eff := parse_date(m.group(0))):
            break
    state = "Uttar Pradesh" if "uttar pradesh" in tl else "Central"

    new_vals = find_aspects(text)
    doc_terms = content_terms(text)
    changes: list[ChangeItem] = []
    cites: dict[tuple[str, str], Citation] = {}
    for aspect, (new, new_sent) in new_vals.items():
        pool = list(related)
        if search_fn is not None:
            ids = {c.chunk_id for c in pool}
            pool += [c for c in search_fn(new_sent) if c.chunk_id not in ids]
        prev_val, prev_c = _best_prior(aspect, new_sent, doc_terms, pool)
        cit = Citation(act=prev_c.act, section=prev_c.section, state=prev_c.state, date=prev_c.date) if prev_c else None
        if cit:
            cites[(cit.act, cit.section)] = cit
        if prev_val is None:
            changes.append(ChangeItem(aspect=aspect, new_value=new, note="No prior rule found in corpus (new obligation)."))
        elif prev_val != new:
            changes.append(ChangeItem(aspect=aspect, new_value=new, previous_value=prev_val, prior_citation=cit,
                                      note=f"Changed from {prev_val} to {new}"
                                           + (" (prior text is marked superseded in corpus)" if prev_c.status == "superseded" else "")))
        else:
            old_val, old_c = _best_prior(aspect, new_sent, doc_terms, pool, status="superseded")
            if old_val and old_val != new:
                old_cit = Citation(act=old_c.act, section=old_c.section, state=old_c.state, date=old_c.date)
                cites[(old_cit.act, old_cit.section)] = old_cit
                changes.append(ChangeItem(aspect=aspect, new_value=new, previous_value=old_val, prior_citation=old_cit,
                                          note=f"Changed from {old_val} ({old_c.section}, now superseded); "
                                               f"corpus already reflects the new rule in {prev_c.section}."))
            else:
                changes.append(ChangeItem(aspect=aspect, new_value=new, previous_value=prev_val, prior_citation=cit,
                                          note="Unchanged versus the current corpus rule (corpus already reflects this)."))

    applies = _sentences_with(text, ["applies to", "apply to", "employing", "establishment in which", "or more employees"])
    deadlines = _sentences_with(text, ["within", "on or before", "deadline", "due date", "by the"])
    penalties = _sentences_with(text, ["fine", "penalt", "prosecution", "interest", "damages", "imprisonment"])
    for m in re.finditer(r"(Section\s+[\w().-]+)\s+of\s+the\s+([A-Z][\w ,'()]+?\d{4})", text):
        cites[(m.group(2), m.group(1))] = Citation(act=m.group(2), section=m.group(1))
    for m in re.finditer(r"under the ((?:Code|Act)[\w ,'()]*?\d{4})", text):
        cites.setdefault((m.group(1), "(enabling provision)"), Citation(act=m.group(1), section="(enabling provision)"))

    actions = []
    for ch in changes:
        if ch.previous_value and ch.previous_value != ch.new_value:
            actions.append(f"Update '{ch.aspect}' from {ch.previous_value} to {ch.new_value}"
                           + (f" effective {eff}" if eff else "") + " in payroll/HR compliance rules.")
        elif not ch.previous_value:
            actions.append(f"Implement new requirement: {ch.aspect} = {ch.new_value}.")
    if any("regist" in s.lower() for s in deadlines + applies):
        actions.append("Identify newly covered employees/establishments and complete registration on the portal.")
    for d in deadlines:
        actions.append(f"Calendar the deadline: {d}")
    if penalties:
        actions.append("Brief compliance owners on penalty exposure and set reminders before due dates.")

    return ObligationExtraction(
        title=title[:160], issuing_authority=authority, effective_date=eff, state=state,
        what_changed=changes, applies_to=applies, deadline=deadlines, penalty=penalties,
        citations=list(cites.values()), action_items=list(dict.fromkeys(actions)),
    )


def related_query(text: str) -> str:
    terms = sorted(content_terms(text), key=len, reverse=True)[:40]
    return " ".join(terms)
