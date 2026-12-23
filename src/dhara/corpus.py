"""Build the section-level corpus from all sources (parallel downloads, with fallbacks)."""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .config import LAWS, SOURCES, citation_key
from .pdf_extract import extract_income_tax_en
from .scrape import BASE, Section, fetch, parse_act_page

WAYBACK = "https://web.archive.org/web/2026id_/{url}"


def _candidate_urls(url: str) -> list[str]:
    alts = [url]
    if url.startswith("http://"):
        alts.append("https://" + url[len("http://"):])
    alts.append(WAYBACK.format(url=url))  # Internet Archive copy if the live site is down
    return alts


def _fetch_any(url: str, cache_dir: Path, **kw) -> tuple[str, str]:
    errors = []
    for u in _candidate_urls(url):
        try:
            return fetch(u, cache_dir, **kw), u
        except Exception as e:  # noqa: BLE001
            errors.append(f"{u}: {e}")
    raise RuntimeError(" | ".join(errors))


def _fetch_bytes(url: str, cache_dir: Path, timeout: int = 300, retries: int = 3) -> tuple[bytes, str]:
    import requests

    cache_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for u in _candidate_urls(url):
        path = cache_dir / (hashlib.sha1(u.encode()).hexdigest()[:16] + ".bin")
        if path.exists() and path.stat().st_size > 1000:
            return path.read_bytes(), u
        for attempt in range(retries):
            try:
                r = requests.get(u, timeout=timeout, headers={"User-Agent": "dhara-rag research"})
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    raise RuntimeError("not a PDF")
                path.write_bytes(r.content)
                return r.content, u
            except Exception as e:  # noqa: BLE001
                errors.append(f"{u} (try {attempt + 1}): {e}")
                time.sleep(3 * (attempt + 1))
    raise RuntimeError(" | ".join(errors))


def _load_source(src: dict, cache_dir: Path) -> tuple[dict, list[Section]]:
    t0 = time.time()
    meta = {**src, "ok": False}
    try:
        if src["kind"] == "bdlaws":
            url = f"{BASE}/act-print-{src['act_id']}.html"
            html, used = _fetch_any(url, cache_dir, timeout=600, retries=3)
            title, secs = parse_act_page(html, src["law_id"], src["lang"], src["act_id"])
            meta.update(title=title, fetched_from=used, sha1=hashlib.sha1(html.encode()).hexdigest())
        else:
            pdf, used = _fetch_bytes(src["url"], cache_dir)
            secs, stats = extract_income_tax_en(pdf, url=src["url"])
            meta.update(title=LAWS[src["law_id"]]["name_en"], fetched_from=used,
                        sha1=hashlib.sha1(pdf).hexdigest(), pdf_stats=stats)
        meta.update(ok=True, n_rows=len(secs))
    except Exception as e:  # noqa: BLE001 - one broken source must not kill the run
        secs = []
        meta["error"] = str(e)[:2000]
    meta["seconds"] = round(time.time() - t0, 1)
    return meta, secs


def build_corpus(cache_dir: Path, skip: list[str] | None = None) -> tuple[list[dict], list[dict]]:
    """Returns (sections as dicts, per-source metadata). Omitted/unnumbered rows are dropped."""
    skip = set(skip or [])
    todo = [s for s in SOURCES if f"{s['law_id']}:{s['lang']}" not in skip]
    with ThreadPoolExecutor(max_workers=len(todo)) as ex:
        results = list(ex.map(lambda s: _load_source(s, cache_dir), todo))

    sections, metas = [], []
    for meta, secs in results:
        kept = [s for s in secs if s.section_no and not s.omitted]
        # Keep the first occurrence if a number repeats (shouldn't happen on bdlaws).
        seen, uniq = set(), []
        for s in kept:
            if s.section_no not in seen:
                seen.add(s.section_no)
                uniq.append(s)
        meta["n_sections_kept"] = len(uniq)
        meta["n_dropped_omitted_or_unnumbered"] = len(secs) - len(kept)
        metas.append(meta)
        for s in uniq:
            d = asdict(s)
            d["section_id"] = f"{s.law_id}:{s.lang}:{s.section_no}"
            d["gold_key"] = f"{s.law_id}:{s.section_no}"  # language-independent key
            d["cite"] = citation_key(s.law_id, s.section_no)
            sections.append(d)
    return sections, metas


def alignment_report(sections: list[dict]) -> dict:
    """How many section numbers exist in both languages for each law."""
    out = {}
    for law in LAWS:
        en = {s["section_no"] for s in sections if s["law_id"] == law and s["lang"] == "en"}
        bn = {s["section_no"] for s in sections if s["law_id"] == law and s["lang"] == "bn"}
        out[law] = {"en": len(en), "bn": len(bn), "both": len(en & bn),
                    "only_en": sorted(en - bn)[:20], "only_bn": sorted(bn - en)[:20]}
    return out


def save_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
