"""Retrieval and answer metrics."""
from __future__ import annotations

import math
import re

import numpy as np

from .text import bn_digits_to_ascii, clean_text, detect_lang


# ------------------------------------------------------------------ retrieval
def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    return len(set(ranked[:k]) & gold) / len(gold) if gold else 0.0


def mrr_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    for i, g in enumerate(ranked[:k]):
        if g in gold:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, g in enumerate(ranked[:k]) if g in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0


def retrieval_scores(ranked: list[str], gold: set[str]) -> dict:
    return {
        "recall@1": recall_at_k(ranked, gold, 1),
        "recall@5": recall_at_k(ranked, gold, 5),
        "recall@10": recall_at_k(ranked, gold, 10),
        "mrr@10": mrr_at_k(ranked, gold, 10),
        "ndcg@10": ndcg_at_k(ranked, gold, 10),
    }


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI of the mean (so small differences aren't over-read)."""
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = arr[rng.integers(0, len(arr), (n_boot, len(arr)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ------------------------------------------------------------- answer parsing
REFUSAL_EN = "I can't find this in the documents."
REFUSAL_BN = "নথিগুলোতে এই তথ্য পাওয়া যায়নি।"
_REFUSAL_PATTERNS = re.compile(
    r"can['’]?t find this|cannot find this|could not find|couldn['’]?t find|not (found|available|mentioned|contained) in the (provided )?(documents|passages)"
    r"|পাওয়া যায়নি|পাওয়া যায় নি|পাওয়া যায়নি|উল্লেখ নেই|তথ্য নেই",
    re.I,
)

# Citation keys the model is asked to copy, e.g. [Labour Act §27], [Constitution Art. 7],
# possibly several in one bracket separated by ; or ,
_BRACKET = re.compile(r"\[([^\[\]]{3,200})\]")
_ONE_CITE = re.compile(r"(Constitution|Labour Act|Income[- ]Tax Act)\s*(?:§|Art\.?|Article|Section|s\.)\s*([0-9০-৯]+[A-Za-zক-ঙ]?)", re.I)
_LAW_MAP = {"constitution": "constitution", "labour act": "labour", "income tax act": "income_tax", "income-tax act": "income_tax"}


def is_refusal(answer: str) -> bool:
    a = clean_text(answer)
    return bool(_REFUSAL_PATTERNS.search(a)) and len(a) < 400


def parse_citations(answer: str) -> list[str]:
    """Return language-independent gold keys like 'labour:27' in order of appearance."""
    keys: list[str] = []
    for br in _BRACKET.findall(answer):
        for m in _ONE_CITE.finditer(br):
            law = _LAW_MAP[re.sub(r"[- ]+", " ", m.group(1).lower())]
            no = bn_digits_to_ascii(m.group(2)).upper()
            k = f"{law}:{no}"
            if k not in keys:
                keys.append(k)
    return keys


def strip_citations(answer: str) -> str:
    return re.sub(r"\s*\[[^\[\]]{3,200}\]", "", answer).strip()


def language_matches(question: str, answer: str) -> bool:
    body = strip_citations(answer)
    return detect_lang(body) == detect_lang(question) if body else False


def token_f1(pred: str, gold: str) -> float:
    """Lexical overlap with the reference answer (crude, reported next to the judge)."""
    from .text import tokenize

    p, g = tokenize(strip_citations(pred)), tokenize(gold)
    if not p or not g:
        return 0.0
    common = {}
    for t in p:
        if t in g:
            common[t] = min(p.count(t), g.count(t))
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?।])\s+|\n+", strip_citations(text))
    return [p.strip() for p in parts if len(p.strip()) > 12]
