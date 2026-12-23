"""Structure-aware chunking: one chunk per section; long sections are split at
clause boundaries ("(1)", "(ক)", "Provided", ...) and every piece keeps the
section header so it can be cited on its own."""
from __future__ import annotations

import re

from .config import LAWS

_CLAUSE_START = re.compile(r"^\s*(\([0-9০-৯]{1,3}[A-Za-zক-ঙ]?\)|\([a-zক-ন]{1,2}\)|\([ivx]{1,5}\)|Provided|Explanation|তবে শর্ত|ব্যাখ্যা)")


def section_header(sec: dict) -> str:
    law = LAWS[sec["law_id"]]
    if sec["lang"] == "bn":
        name, unit = law["name_bn"], law["unit_bn"]
    else:
        name, unit = law["name_en"], law["unit_en"]
    no = sec["section_no"]
    title = sec.get("title") or ""
    return f"{name} — {unit} {no}: {title}".strip()


def _split_long(body: str, max_chars: int) -> list[str]:
    lines = [ln for ln in body.split("\n") if ln.strip()]
    pieces, cur = [], ""
    for ln in lines:
        boundary = bool(_CLAUSE_START.match(ln))
        if cur and len(cur) + len(ln) + 1 > max_chars and (boundary or len(cur) > max_chars * 0.6):
            pieces.append(cur)
            cur = ln
        else:
            cur = f"{cur}\n{ln}" if cur else ln
        # A single giant line (e.g. a long table row run): hard-split on sentence ends.
        while len(cur) > max_chars * 1.5:
            cut = max(cur.rfind("। ", 0, max_chars), cur.rfind("; ", 0, max_chars), cur.rfind(". ", 0, max_chars))
            cut = cut + 1 if cut > max_chars * 0.3 else max_chars
            pieces.append(cur[:cut].strip())
            cur = cur[cut:].strip()
    if cur:
        pieces.append(cur)
    return pieces


def chunk_sections(sections: list[dict], max_chars: int = 1800) -> list[dict]:
    chunks = []
    for sec in sections:
        header = section_header(sec)
        bodies = _split_long(sec["text"], max_chars) if len(sec["text"]) > max_chars else [sec["text"]]
        n = len(bodies)
        for i, body in enumerate(bodies):
            label = header + (f" (part {i + 1}/{n})" if n > 1 else "")
            chunks.append({
                "chunk_id": f"{sec['section_id']}#{i}",
                "section_id": sec["section_id"],
                "gold_key": sec["gold_key"],
                "law_id": sec["law_id"],
                "lang": sec["lang"],
                "section_no": sec["section_no"],
                "title": sec.get("title", ""),
                "part": sec.get("part", ""),
                "chapter": sec.get("chapter", ""),
                "cite": sec["cite"],
                "url": sec.get("url", ""),
                "header": label,
                "text": body,
                # What the retrievers see: header + structure + body.
                "index_text": f"{label}\n{sec.get('part', '')} {sec.get('chapter', '')}\n{body}".strip(),
                "piece": i,
                "n_pieces": n,
            })
    return chunks
