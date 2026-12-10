"""Tokenisation tuned for statutes: keeps section numbers like `2(88)`, `4-C`, `609(e)`
as single tokens and adds `section_<n>` joint tokens so "Section 18" matches exactly."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the of to in on for by with and or is are be been was were shall may any such
    which that this these those it its as at from under per not no than into if where when
    who whom whose there their them he she his her i we you our your do does did can could
    would should will what how many much also all other each every more most only same
    has have had about up out than then so being upon within without whether""".split()
)

NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "fourteen": "14", "fifteen": "15",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "eighty": "80",
    "hundred": "100",
}

_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*(?:-[a-z](?![a-z]))?(?:\(\w+\))*|[a-z]+(?:-[a-z]+)*")
_SECTION_RE = re.compile(r"\bsection\s+(\d+[a-z]?(?:-[a-z])?(?:\(\w+\))*)", re.I)


def _norm_num(tok: str) -> str:
    if re.fullmatch(r"\d{1,3}(,\d{2,3})+", tok):
        return tok.replace(",", "")
    return tok


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    t = text.lower().replace("₹", " rs ").replace("’", "'")
    toks = [_norm_num(x) for x in _TOKEN_RE.findall(t)]
    if not keep_stopwords:
        toks = [x for x in toks if x not in STOPWORDS and (len(x) > 1 or x.isdigit())]
    toks += [f"section_{m.group(1).lower()}" for m in _SECTION_RE.finditer(text)]
    return toks


def stem(tok: str) -> str:
    """Very light suffix stripping so 'working'~'work', 'hours'~'hour', 'employees'~'employee'."""
    for suf in ("ing", "ed", "es", "s"):
        if len(tok) > 4 + len(suf) - 1 and tok.endswith(suf) and not tok.endswith("ss"):
            return tok[: -len(suf)]
    return tok


def content_terms(text: str) -> set[str]:
    """Content words used for overlap scoring (number words folded to digits, light stemming)."""
    out = set()
    for tok in tokenize(text):
        if tok.startswith("section_"):
            continue
        tok = NUMBER_WORDS.get(tok, tok)
        out.add(tok if tok[0].isdigit() else stem(tok))
    return out


_NUM_RE = re.compile(r"(?<![\w(])(\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)(?![\w)])")


def numbers_in(text: str) -> set[str]:
    """Numeric facts in a sentence (₹ amounts, %, hours). Normalised to plain strings."""
    t = text.replace("₹", " ")
    nums = set()
    for m in _NUM_RE.finditer(t):
        v = m.group(1).replace(",", "")
        if "." in v:
            v = v.rstrip("0").rstrip(".")
        nums.add(v)
    for w, d in NUMBER_WORDS.items():
        if re.search(rf"\b{w}\b", t.lower()):
            nums.add(d)
    return nums


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;])\s+(?=[A-Z\"(])", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 20]
