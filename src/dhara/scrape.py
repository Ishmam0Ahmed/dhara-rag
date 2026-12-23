"""Download and parse laws from bdlaws.minlaw.gov.bd.

The site's "print" page (act-print-<id>.html) holds the whole act on one page.
Each section is a `div.row.lineremoves` with:
  - optional `.act-part-group`  (.act-part-no / .act-part-name)
  - optional `.act-chapter-group` (.act-chapter-no / .act-chapter-name)
  - `.txt-head`    section title
  - `.txt-details` section body, starting with the number: "7." (EN) or "৭।" (BN)
Amendment footnotes are `span.footnote[title]` with a `<sup>` marker number.

The site is slow (a full act can take ~2 minutes), so we use long timeouts,
retries and an on-disk cache.
"""
from __future__ import annotations

import hashlib
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

from .text import clean_text, normalize_section_no

BASE = "http://bdlaws.minlaw.gov.bd"
USER_AGENT = "dhara-rag research scraper (+https://github.com/Ishmam0Ahmed)"

_SEC_NUM_RE = {
    # "7.", "2A.", "[7A.", "33." ...
    "en": re.compile(r"^\[?\s*(\d+[A-Z]{0,2})\s*\.(?!\d)"),
    # "৭।", "৭৷", "২ক।", "[৪ক।" (danda variants normalised by clean_text)
    "bn": re.compile(r"^\[?\s*([০-৯]+[ক-ঙ]?)\s*\u0964"),
}
_OMITTED_TITLE_RE = re.compile(r"\[\s*(omitted|repealed|বিলুপ্ত|রহিত)\s*\]", re.I)
_OMITTED_WORD_RE = re.compile(r"omitted|repealed|বিলুপ্ত|রহিত|\*\*\*", re.I)


@dataclass
class Section:
    law_id: str
    lang: str
    act_id: int
    section_no: str | None  # normalised ("7A"); None if the row has no number
    title: str
    text: str  # cleaned body incl. the leading number
    part: str = ""
    chapter: str = ""
    url: str = ""
    omitted: bool = False
    footnotes: list[str] = field(default_factory=list)
    order: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ fetching
def fetch(url: str, cache_dir: Path, timeout: int = 300, retries: int = 4, sleep: float = 5.0) -> str:
    """GET with an on-disk cache. Raises RuntimeError after `retries` failures."""
    import requests

    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(url.encode()).hexdigest()[:16]
    path = cache_dir / f"{key}.html"
    if path.exists() and path.stat().st_size > 1000:
        return path.read_text(encoding="utf-8")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            r.encoding = "utf-8"
            html = r.text
            if len(html) < 1000:
                raise RuntimeError(f"suspiciously short response ({len(html)} bytes)")
            path.write_text(html, encoding="utf-8")
            return html
        except Exception as e:  # noqa: BLE001 - we retry on anything network-ish
            last_err = e
            print(f"  fetch attempt {attempt}/{retries} failed for {url}: {e}")
            time.sleep(sleep * attempt)
    raise RuntimeError(f"could not fetch {url}: {last_err}")


# ------------------------------------------------------------------- parsing
def _node_text(node: Tag) -> str:
    """Text of a node with footnote markers removed and line breaks kept."""
    node = BeautifulSoup(str(node), "lxml")
    for sup in node.select("span.footnote sup, span.word-formet"):
        sup.decompose()
    # Tables (tax rates etc.): one line per row, cells separated by " | ".
    for tr in node.find_all("tr"):
        cells = [clean_text(td.get_text(" ")) for td in tr.find_all(["td", "th"])]
        tr.replace_with(NavigableString("\n" + " | ".join(c for c in cells if c) + "\n"))
    for br in node.find_all("br"):
        br.replace_with(NavigableString("\n"))
    # The site separates clauses with empty <div class="clbr"> / <div class="na">.
    for div in node.select("div.clbr, div.na"):
        div.replace_with(NavigableString("\n"))
    for p in node.find_all("p"):
        p.insert_before(NavigableString("\n"))
        p.insert_after(NavigableString("\n"))
    text = node.get_text()
    return clean_text(text)


def _footnotes(node: Tag) -> list[str]:
    return [clean_text(s.get("title", "")) for s in node.select("span.footnote") if s.get("title")]


def parse_act_page(html: str, law_id: str, lang: str, act_id: int) -> tuple[str, list[Section]]:
    """Parse an act-print page. Returns (act title, sections in page order)."""
    soup = BeautifulSoup(html, "lxml")
    h3 = soup.find("h3")
    act_title = clean_text(h3.get_text(" ")) if h3 else f"act-{act_id}"
    num_re = _SEC_NUM_RE[lang]

    part, chapter = "", ""
    sections: list[Section] = []
    for i, row in enumerate(soup.select("div.lineremoves")):
        pg = row.select_one(".act-part-group")
        if pg:
            no = _node_text(pg.select_one(".act-part-no")) if pg.select_one(".act-part-no") else ""
            name = _node_text(pg.select_one(".act-part-name")) if pg.select_one(".act-part-name") else ""
            part = " ".join(x for x in (no, name) if x)
            chapter = ""  # a new part resets the chapter
        cg = row.select_one(".act-chapter-group")
        if cg:
            no = _node_text(cg.select_one(".act-chapter-no")) if cg.select_one(".act-chapter-no") else ""
            name = _node_text(cg.select_one(".act-chapter-name")) if cg.select_one(".act-chapter-name") else ""
            chapter = " ".join(x for x in (no, name.split("\n")[0]) if x)

        head = row.select_one(".txt-head")
        details = row.select_one(".txt-details")
        if details is None:
            continue
        title = _node_text(head) if head else ""
        body = _node_text(details)
        if not body:
            continue
        m = num_re.match(body)
        sec_no = normalize_section_no(m.group(1)) if m else None
        # Rows like "[OMITTED]" / "৫৮ক [বিলুপ্ত]" with body "[***]" carry no law text.
        omitted = (
            sec_no is None
            or bool(_OMITTED_TITLE_RE.search(title))
            or (len(body) < 160 and bool(_OMITTED_WORD_RE.search(body)))
        )
        sections.append(
            Section(
                law_id=law_id,
                lang=lang,
                act_id=act_id,
                section_no=sec_no,
                title=title.strip("[] ").strip(),
                text=body,
                part=part,
                chapter=chapter,
                url=f"{BASE}/act-{act_id}.html",
                omitted=omitted,
                footnotes=_footnotes(details),
                order=i,
            )
        )
    return act_title, sections


def scrape_act(act_id: int, law_id: str, lang: str, cache_dir: Path, **fetch_kw) -> tuple[str, list[Section]]:
    html = fetch(f"{BASE}/act-print-{act_id}.html", cache_dir, **fetch_kw)
    return parse_act_page(html, law_id, lang, act_id)
