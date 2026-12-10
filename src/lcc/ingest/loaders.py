"""Hierarchical loaders: document -> sections -> chunks.

Markdown is the canonical fixture format (YAML-style front matter + `## Section | Title`
headings + optional `<!-- meta: k=v; k=v -->` per-section overrides). HTML and PDF
loaders normalise into the same intermediate `RawSection` list so the chunker is shared.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable

from lcc.schemas import Chunk

META_RE = re.compile(r"<!--\s*meta:(.*?)-->", re.S)
HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.M)
SECTION_LIKE_RE = re.compile(r"^(Section\s+[\w().\-]+|Rule\s+\d+\w*|Para\s+\d+\w*)\b", re.I)

MAX_CHUNK_CHARS = 900


@dataclass
class RawSection:
    section: str
    title: str
    text: str
    meta: dict[str, str] = field(default_factory=dict)


@dataclass
class RawDocument:
    meta: dict[str, str]
    sections: list[RawSection]
    path: str = ""


# --------------------------------------------------------------------------- helpers
def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    _, fm, body = text.split("---", 2)
    meta = {}
    for line in fm.strip().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, body


def _parse_meta_comment(block: str) -> tuple[dict[str, str], str]:
    meta: dict[str, str] = {}
    m = META_RE.search(block)
    if m:
        for part in m.group(1).split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                meta[k.strip()] = v.strip()
        block = META_RE.sub("", block)
    return meta, block.strip()


def _split_heading(heading: str) -> tuple[str, str]:
    if "|" in heading:
        sec, title = heading.split("|", 1)
        return sec.strip(), title.strip()
    m = SECTION_LIKE_RE.match(heading)
    if m:
        return m.group(1).strip(), heading[m.end():].strip(" -—:")
    return heading.strip(), ""


# --------------------------------------------------------------------------- loaders
def load_markdown(path: Path) -> RawDocument:
    text = path.read_text(encoding="utf-8")
    meta, body = parse_front_matter(text)
    parts = HEADING_RE.split(body)
    sections: list[RawSection] = []
    # parts = [preamble, h1, body1, h2, body2, ...]
    for i in range(1, len(parts), 2):
        sec, title = _split_heading(parts[i])
        smeta, sbody = _parse_meta_comment(parts[i + 1])
        if sbody:
            sections.append(RawSection(sec, title, " ".join(sbody.split()), smeta))
    return RawDocument(meta, sections, str(path))


class _HTMLSections(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.sections: list[tuple[str, list[str]]] = []
        self._in_heading = False
        self._heading_buf: list[str] = []
        self.meta: dict[str, str] = {}

    def handle_starttag(self, tag, attrs):
        if tag in ("h2", "h3"):
            self._in_heading = True
            self._heading_buf = []
        if tag == "meta":
            a = dict(attrs)
            if a.get("name", "").startswith("lcc:"):
                self.meta[a["name"][4:]] = a.get("content", "")

    def handle_endtag(self, tag):
        if tag in ("h2", "h3") and self._in_heading:
            self._in_heading = False
            self.sections.append(("".join(self._heading_buf).strip(), []))

    def handle_data(self, data):
        if self._in_heading:
            self._heading_buf.append(data)
        elif self.sections and data.strip():
            self.sections[-1][1].append(data.strip())


def load_html(path: Path) -> RawDocument:
    p = _HTMLSections()
    p.feed(path.read_text(encoding="utf-8"))
    sections = []
    for heading, texts in p.sections:
        sec, title = _split_heading(heading)
        body = " ".join(" ".join(texts).split())
        if body:
            sections.append(RawSection(sec, title, body))
    return RawDocument(p.meta, sections, str(path))


def load_pdf(path: Path, meta: dict[str, str] | None = None) -> RawDocument:
    try:
        from pypdf import PdfReader  # optional dependency
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("PDF support needs `pip install pypdf` (extra: [pdf])") from e
    text = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(path)).pages)
    return RawDocument(meta or {}, split_plain_text(text), str(path))


def split_plain_text(text: str) -> list[RawSection]:
    """Split statute-like plain text on 'Section N' / numbered-section starts."""
    pat = re.compile(r"(?m)^\s*(?:Section\s+)?(\d+[A-Z]?(?:-[A-Z])?)\.\s+")
    idx = [(m.start(), m.group(1)) for m in pat.finditer(text)]
    out: list[RawSection] = []
    for n, (start, num) in enumerate(idx):
        end = idx[n + 1][0] if n + 1 < len(idx) else len(text)
        body = " ".join(text[start:end].split())
        out.append(RawSection(f"Section {num}", "", body))
    if not out and text.strip():
        out.append(RawSection("Full text", "", " ".join(text.split())))
    return out


LOADERS = {".md": load_markdown, ".markdown": load_markdown, ".html": load_html, ".htm": load_html, ".pdf": load_pdf}


# --------------------------------------------------------------------------- chunking
def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _split_long(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    sents = re.split(r"(?<=[.;])\s+", text)
    out, buf = [], ""
    for s in sents:
        if buf and len(buf) + len(s) + 1 > limit:
            out.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        out.append(buf)
    return out


def document_to_chunks(doc: RawDocument) -> list[Chunk]:
    m = doc.meta
    doc_id = m.get("doc_id") or _slug(Path(doc.path).stem)
    chunks: list[Chunk] = []
    for sec in doc.sections:
        sm = {**m, **sec.meta}
        parent = f"{doc_id}::{_slug(sec.section)}"
        parts = _split_long(sec.text)
        for i, part in enumerate(parts):
            chunks.append(
                Chunk(
                    chunk_id=parent if len(parts) == 1 else f"{parent}::{i}",
                    text=part,
                    act=sm.get("act", doc_id),
                    section=sec.section,
                    state=sm.get("state", "Central"),
                    date=sm.get("date", "1970-01-01"),
                    status=sm.get("status", "active"),  # type: ignore[arg-type]
                    supersedes_ref=sm.get("supersedes_ref") or None,
                    title=sec.title,
                    parent_id=parent if len(parts) > 1 else None,
                    doc_id=doc_id,
                    authority=sm.get("authority", ""),
                    source_url=sm.get("source_url", ""),
                )
            )
    return chunks


def iter_documents(root: Path) -> Iterable[RawDocument]:
    for p in sorted(root.rglob("*")):
        if p.parent.name == "samples" or p.name.upper().startswith("DATA_NOTICE"):
            continue
        loader = LOADERS.get(p.suffix.lower())
        if loader and p.is_file():
            yield loader(p)


def load_corpus(root: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in iter_documents(root):
        chunks.extend(document_to_chunks(doc))
    ids = [c.chunk_id for c in chunks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate chunk ids: {sorted(dupes)}")
    return chunks
