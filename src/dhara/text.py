"""Unicode helpers for mixed Bangla/English legal text.

Everything that touches raw text goes through `clean_text` (for storage/display)
or `tokenize` (for BM25). Keeping both here means the indexer, the eval set
builder and the demo all normalise text the same way.
"""
from __future__ import annotations

import re
import unicodedata

BN_DIGITS = "০১২৩৪৫৬৭৮৯"
_BN2ASCII = str.maketrans(BN_DIGITS, "0123456789")
# Bangla letter suffixes used in section numbers (e.g. ৭ক -> 7A).
_BN_SUFFIX = {"ক": "A", "খ": "B", "গ": "C", "ঘ": "D", "ঙ": "E", "চ": "F", "ছ": "G", "জ": "H"}

# Zero-width / invisible characters that leak in from the website's HTML.
_ZW_ALWAYS = re.compile("[\u200b\u2060\ufeff\u00ad]")
_ZWJ_ZWNJ = re.compile("[\u200c\u200d]")
_BN_CHAR = re.compile("[\u0980-\u09ff]")
_WS = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
_MULTI_NL = re.compile(r"\n{3,}")


def is_bangla_char(ch: str) -> bool:
    return "\u0980" <= ch <= "\u09ff"


def bangla_ratio(text: str) -> float:
    """Share of letters that are Bangla (ignores digits, spaces, punctuation)."""
    letters = [c for c in text if c.isalpha() or unicodedata.category(c) in ("Mn", "Mc")]
    if not letters:
        return 0.0
    return sum(is_bangla_char(c) for c in letters) / len(letters)


def detect_lang(text: str) -> str:
    return "bn" if bangla_ratio(text) >= 0.5 else "en"


def _strip_zw(text: str) -> str:
    text = _ZW_ALWAYS.sub("", text)

    # ZWJ/ZWNJ are meaningful between Bangla letters (conjunct control) but are
    # junk elsewhere (e.g. "People\u200c\u200d's" in the Constitution title).
    def repl(m: re.Match) -> str:
        s, i = m.string, m.start()
        prev_bn = i > 0 and is_bangla_char(s[i - 1])
        next_bn = i + 1 < len(s) and is_bangla_char(s[i + 1])
        return m.group(0) if (prev_bn and next_bn) else ""

    return _ZWJ_ZWNJ.sub(repl, text)


def clean_text(text: str) -> str:
    """Normalise for storage: NFC, invisible chars, danda variants, quotes, spaces."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _strip_zw(text)
    # The site mixes U+09F7 (Bengali currency numerator four, looks like a danda)
    # with the real danda U+0964.
    text = text.replace("\u09f7", "\u0964")
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\r", "\n")
    text = _WS.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


def bn_digits_to_ascii(text: str) -> str:
    return text.translate(_BN2ASCII)


def normalize_section_no(raw: str) -> str:
    """'৭ক' -> '7A', '2A' -> '2A', '১২' -> '12', ' 27 ' -> '27'."""
    s = bn_digits_to_ascii(raw.strip())
    s = "".join(_BN_SUFFIX.get(ch, ch) for ch in s)
    s = re.sub(r"[^0-9A-Za-z]", "", s)
    return s.upper()


# ---------------------------------------------------------------- tokenising
_EN_STOP = set(
    """a an the of to in on for by with and or not be is are was were shall may any such
    this that these those as at from it its into under which who whom whose than then
    there their them they he she his her have has had been being do does did so if no
    other all each every per upon said""".split()
)
# Small, conservative Bangla function-word list (statutory register).
_BN_STOP = set(
    """এবং ও বা যে যাহা যাহার যাহাতে এই উক্ত কোন কোনো কোনও তাহা তাহার তাহাদের তিনি হইবে
    হইয়াছে হইতে করিয়া করা করিতে করিবে হয় হইলে জন্য দ্বারা মধ্যে সহিত অথবা কিংবা না
    নহে থাকিবে থাকে প্রতি সেই এমন এইরূপ উহা উহার যদি তবে কি কী""".split()
)
_TOKEN_RE = re.compile(r"[\u0980-\u09ff]+|[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Tokenizer for BM25. Python's \\w drops Bangla vowel signs, so we use explicit ranges."""
    text = clean_text(text).lower()
    text = bn_digits_to_ascii(text)
    text = text.replace("\u0964", " ")  # danda
    toks = _TOKEN_RE.findall(text)
    out = []
    for t in toks:
        if t in _EN_STOP or t in _BN_STOP:
            continue
        if t.isascii() and len(t) > 3:
            t = _light_en_stem(t)
        out.append(t)
    return out


def _light_en_stem(t: str) -> str:
    for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            if suf == "ies":
                return t[: -3] + "y"
            return t[: -len(suf)]
    return t
