"""Extract sections from the NBR gazette PDF of the Income Tax Act, 2023 (English).

Gazette PDFs are messy:
  * every page has a running header typed in a legacy Bangla font (SutonnyMJ/Bijoy),
    which PDF text extraction returns as Latin garbage, e.g. "evsjv‡`k †M‡RU, AwZwi³, A‡±vei 16, 2025 10457";
  * bare page numbers, amendment footnotes, and headings that wrap across lines;
  * section headings look like "76. Title.— (1) ..." or "6. Delegation of powers. – (1) ...".

We drop header/footer lines, track PART/CHAPTER headings, then split on section
headings while enforcing increasing section numbers (which rejects numbered list
items inside sections and schedules).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .scrape import Section
from .text import clean_text

# Characters that almost never appear in English statute text but are everywhere
# in Bijoy-encoded Bangla rendered as Latin-1.
_GARBAGE_CHARS = set("†‡¨©ª«¬®¯±²³´µ¶·¸¹º»¼½¾¿ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖ×ØÙÚÛÜÝÞßðñòóôõö÷øùúûüýþÿ`~^")
_GAZETTE_TOKENS = re.compile(r"evsjv|†M‡RU|AwZwi|M‡RU|‡|†")
_PAGE_NO = re.compile(r"^\s*[-–—]?\s*\d{1,5}\s*[-–—]?\s*$")
_FOOTNOTE = re.compile(
    r"^\s*(\d{1,3}|\*{1,3})\s+(The|Substituted|Inserted|Omitted|Added|Clause|Sub-section|Section|Words?)\b"
)
_PART_RE = re.compile(r"^\s*\[?\s*PART\s+([IVXLC]+|\d+)\s*\]?\s*$")
_CHAPTER_RE = re.compile(r"^\s*\[?\s*CHAPTER\s+([IVXLC]+|\d+)\s*\]?\s*$")
_SCHEDULE_RE = re.compile(r"^\s*(THE\s+)?(FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH)\s+SCHEDULE\b")
# Candidate section start at the beginning of a line: "76. " or "[76A. "
_SEC_START = re.compile(r"(?m)^\[?\s*(\d{1,3}[A-Z]{0,2})\.\s+(?=[A-Z\[(\"'])")
# The heading ends with ".—" ". –" ".-" ":—" (em/en dash or hyphen after a period).
_HEAD_END = re.compile(r"[.:]\s*[—–-]{1,2}\s*")


def is_garbage_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if _GAZETTE_TOKENS.search(s):
        return True
    if _PAGE_NO.match(s):
        return True
    bad = sum(c in _GARBAGE_CHARS for c in s)
    return bad >= 2 and bad / max(len(s), 1) > 0.05


def pdf_to_lines(pdf_bytes: bytes) -> list[str]:
    import pymupdf  # PyMuPDF

    lines: list[str] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            for line in page.get_text("text").split("\n"):
                lines.append(line.rstrip())
    return lines


@dataclass
class _Heading:
    kind: str
    label: str


def clean_lines(lines: list[str]) -> tuple[list[str], dict]:
    kept, stats = [], {"dropped_garbage": 0, "dropped_footnote": 0}
    for ln in lines:
        if is_garbage_line(ln):
            stats["dropped_garbage"] += 1
            continue
        if _FOOTNOTE.match(ln) and len(ln) < 300:
            stats["dropped_footnote"] += 1
            continue
        kept.append(ln.strip())
    return kept, stats


def split_sections(lines: list[str], law_id: str = "income_tax", lang: str = "en", url: str = "") -> tuple[list[Section], dict]:
    """Turn cleaned lines into Section objects (see module docstring)."""
    # 1) Mark PART / CHAPTER headings (heading line + following all-caps title line).
    text_lines: list[str] = []
    markers: dict[int, _Heading] = {}
    i = 0
    stop_at = None
    while i < len(lines):
        ln = lines[i]
        if _SCHEDULE_RE.match(ln) and len(text_lines) > 10:
            stop_at = len(text_lines)
            break
        m_part, m_ch = _PART_RE.match(ln), _CHAPTER_RE.match(ln)
        if m_part or m_ch:
            label = ln.strip(" []")
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if nxt and nxt.upper() == nxt and re.search("[A-Z]", nxt) and not _SEC_START.match(nxt):
                label = f"{label} {nxt.strip(' []')}"
                i += 1
            markers[len(text_lines)] = _Heading("part" if m_part else "chapter", label)
            i += 1
            continue
        text_lines.append(ln)
        i += 1

    # Keep a line-index -> char-offset map so headings can be placed.
    offsets, pos = [], 0
    for ln in text_lines:
        offsets.append(pos)
        pos += len(ln) + 1
    full = "\n".join(text_lines)

    # 2) Find section starts with an increasing-number constraint.
    def num_value(s: str) -> float:
        m = re.match(r"(\d+)([A-Z]*)", s)
        base = int(m.group(1))
        suf = m.group(2)
        return base + (sum((ord(c) - 64) * 0.01 for c in suf) if suf else 0.0)

    starts = []
    last = 0.0
    for m in _SEC_START.finditer(full):
        no = m.group(1)
        val = num_value(no)
        if not (last < val <= last + 40):
            continue
        window = full[m.end(): m.end() + 260]
        h = _HEAD_END.search(window)
        if not h:
            continue
        title = re.sub(r"\s+", " ", window[: h.start()]).strip()
        if not title or len(title) > 220 or "(" == title[:1]:
            continue
        starts.append((m.start(), m.end() + h.end(), no, title))
        last = val

    # 3) Slice bodies and attach the latest PART/CHAPTER seen before each start.
    marker_offsets = sorted((offsets[k] if k < len(offsets) else pos, v) for k, v in markers.items())
    sections: list[Section] = []
    for j, (s0, body0, no, title) in enumerate(starts):
        s1 = starts[j + 1][0] if j + 1 < len(starts) else len(full)
        part = chapter = ""
        for off, mk in marker_offsets:
            if off > s0:
                break
            if mk.kind == "part":
                part, chapter = mk.label, ""
            else:
                chapter = mk.label
        raw = full[s0:s1]
        body = clean_text(_unwrap(raw))
        omitted = bool(re.match(r"^\[?\d+[A-Z]*\.\s*\[?\s*(omitted|\*{3})", body, re.I))
        sections.append(Section(law_id=law_id, lang=lang, act_id=0, section_no=no, title=title.strip(" .[]"),
                                text=body, part=part, chapter=chapter, url=url, omitted=omitted, order=j))
    stats = {"n_sections": len(sections), "stopped_at_schedule": stop_at is not None,
             "n_part_headings": sum(1 for v in markers.values() if v.kind == "part")}
    return sections, stats


def _unwrap(text: str) -> str:
    """Join PDF line-wraps but keep breaks before clause markers like (1), (a), (iv), Provided, Explanation."""
    out = []
    for ln in text.split("\n"):
        if not out:
            out.append(ln)
            continue
        if re.match(r"^\s*(\(\w{1,5}\)|Provided|Explanation|Illustration|\d+\.|\[)", ln) or out[-1].endswith((":", ";", ":—", ":-")):
            out.append(ln)
        else:
            out[-1] = out[-1] + " " + ln
    return "\n".join(out)


def extract_income_tax_en(pdf_bytes: bytes, url: str = "") -> tuple[list[Section], dict]:
    lines = pdf_to_lines(pdf_bytes)
    kept, st1 = clean_lines(lines)
    secs, st2 = split_sections(kept, url=url)
    return secs, {"n_raw_lines": len(lines), **st1, **st2}
