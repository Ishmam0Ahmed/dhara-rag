"""Build the evaluation set: LLM-generated candidates -> rule filters -> LLM verification.

Question types
  en         English question, gold = English (or aligned) section
  bn         Bangla question, gold = Bangla section
  xl_bn2en   Bangla question written from an ENGLISH section (cross-lingual)
  xl_en2bn   English question written from a BANGLA-only section (Labour Act)
  multi      needs two sections of the same law
  unanswerable  hand-written questions the corpus cannot answer (checked against retrieval)

Gold sections use language-independent keys ("constitution:7"), so retrieving
either the English or the Bangla version of the right article counts as a hit.
We deliberately do NOT filter questions by whether our retrievers find them
(that would make the benchmark easy for the systems being measured).
"""
from __future__ import annotations

import json
import random
import re

from .config import LAWS
from .text import bangla_ratio, clean_text, tokenize

# Hand-written unanswerable questions. Each is outside the three laws in the corpus
# (other statutes, fees, procedures, or current figures set by other bodies).
UNANSWERABLE = [
    ("en", "What is the punishment for theft under Bangladeshi law?"),
    ("en", "How many working days does it take to get an e-passport in Bangladesh?"),
    ("en", "What is the maximum speed limit for cars on national highways in Bangladesh?"),
    ("en", "What is the minimum age to get a professional driving licence in Bangladesh?"),
    ("en", "What VAT rate applies to restaurant bills in Bangladesh?"),
    ("en", "How is a Muslim marriage registered with a Kazi in Bangladesh?"),
    ("en", "What fee is charged for registering a land sale deed?"),
    ("en", "What penalty does the Cyber Security Ordinance 2025 set for hacking?"),
    ("en", "What is Bangladesh Bank's current policy repo rate?"),
    ("en", "How long does copyright protection last for a book in Bangladesh?"),
    ("en", "What is the toll for a private car on the Padma Bridge?"),
    ("en", "What is the punishment for possessing yaba tablets?"),
    ("en", "What documents are needed to open a savings account at a bank?"),
    ("en", "How do I get a trade licence from Dhaka North City Corporation?"),
    ("en", "What is the bail procedure for a non-bailable offence?"),
    ("en", "How do I file a complaint with the consumer rights protection authority?"),
    ("en", "What is the fine for riding a motorcycle without a helmet?"),
    ("en", "How many directors sit on the board of Bangladesh Bank?"),
    ("en", "What is the exact minimum monthly wage for garment workers in 2026?"),
    ("en", "Which hospitals provide free dialysis under government schemes?"),
    ("bn", "বাংলাদেশে চুরির শাস্তি কী?"),
    ("bn", "ই-পাসপোর্ট পেতে কত কার্যদিবস লাগে?"),
    ("bn", "মহাসড়কে প্রাইভেট গাড়ির সর্বোচ্চ গতিসীমা কত?"),
    ("bn", "পেশাদার ড্রাইভিং লাইসেন্স পেতে ন্যূনতম বয়স কত?"),
    ("bn", "রেস্টুরেন্টের বিলে কত শতাংশ ভ্যাট দিতে হয়?"),
    ("bn", "কাজী অফিসে মুসলিম বিবাহ নিবন্ধনের ফি কত?"),
    ("bn", "জমির দলিল রেজিস্ট্রেশনের খরচ কত?"),
    ("bn", "সাইবার সুরক্ষা অধ্যাদেশ ২০২৫ অনুযায়ী হ্যাকিংয়ের শাস্তি কী?"),
    ("bn", "বাংলাদেশ ব্যাংকের বর্তমান নীতি সুদহার (রেপো রেট) কত?"),
    ("bn", "বইয়ের কপিরাইট কত বছর পর্যন্ত বহাল থাকে?"),
    ("bn", "পদ্মা সেতুতে প্রাইভেট কারের টোল কত টাকা?"),
    ("bn", "ইয়াবা রাখার শাস্তি কী?"),
    ("bn", "ব্যাংকে সঞ্চয়ী হিসাব খুলতে কী কী কাগজ লাগে?"),
    ("bn", "ঢাকা উত্তর সিটি কর্পোরেশন থেকে ট্রেড লাইসেন্স কীভাবে নিতে হয়?"),
    ("bn", "জামিন অযোগ্য অপরাধে জামিনের প্রক্রিয়া কী?"),
    ("bn", "ভোক্তা অধিকার সংরক্ষণ অধিদপ্তরে অভিযোগ কীভাবে করতে হয়?"),
    ("bn", "হেলমেট ছাড়া মোটরসাইকেল চালালে জরিমানা কত?"),
    ("bn", "বাংলাদেশ ব্যাংকের পরিচালনা পর্ষদে কতজন পরিচালক থাকেন?"),
    ("bn", "২০২৬ সালে পোশাক শ্রমিকদের ন্যূনতম মাসিক মজুরি ঠিক কত টাকা?"),
    ("bn", "সরকারি কোন হাসপাতালে বিনামূল্যে ডায়ালাইসিস করা যায়?"),
]

_SECTION_REF = re.compile(r"(section|article|sec\.|art\.|§|ধারা|অনুচ্ছেদ|উপধারা)\s*[\(\[]?\s*[0-9০-৯]", re.I)
_CONTEXT_REF = re.compile(r"this (section|passage|article|provision|act)|the above|above passage|এই (ধারা|অনুচ্ছেদ|অংশ)|উপরের|উক্ত ধারা", re.I)


def parse_json(text: str) -> dict | None:
    """Pull the first JSON object out of an LLM reply."""
    text = text.strip().strip("`")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    s = m.group(0)
    for candidate in (s, s.replace("'", '"')):
        try:
            v = json.loads(candidate)
            return v if isinstance(v, dict) else None
        except json.JSONDecodeError:
            continue
    return None


def eligible_sections(sections: list[dict], law_id: str | None, lang: str, min_chars: int = 180) -> list[dict]:
    out = []
    for s in sections:
        if s["lang"] != lang or (law_id and s["law_id"] != law_id):
            continue
        if len(s["text"]) < min_chars:
            continue
        out.append(s)
    return out


def _as_passage(sec: dict) -> dict:
    from .chunking import section_header

    return {"header": section_header(sec), "text": sec["text"], "cite": sec["cite"]}


def plan_candidates(sections: list[dict], cfg, rng: random.Random) -> list[dict]:
    """Decide which sections (or section pairs) each candidate question comes from."""
    plans: list[dict] = []
    laws_present = {(s["law_id"], s["lang"]) for s in sections}

    def sample(pool, n):
        pool = pool[:]
        rng.shuffle(pool)
        return pool[:n]

    def add(qtype, q_lang, pool, n):
        for s in sample(pool, n):
            plans.append({"qtype": qtype, "q_lang": q_lang, "sources": [s]})

    os_ = cfg.oversample
    en_pool = eligible_sections(sections, None, "en")
    bn_pool = eligible_sections(sections, None, "bn")
    add("en", "en", en_pool, round(cfg.n_en * os_))
    add("bn", "bn", bn_pool, round(cfg.n_bn * os_))
    add("xl_bn2en", "bn", en_pool, round(cfg.n_xl_bn2en * os_))
    if ("labour", "bn") in laws_present:
        add("xl_en2bn", "en", eligible_sections(sections, "labour", "bn"), round(cfg.n_xl_en2bn * os_))

    # Multi-section: adjacent sections in the same chapter (falls back to same part).
    n_multi = round(cfg.n_multi * os_)
    pairs = []
    for lang in ("en", "bn"):
        pool = sorted(eligible_sections(sections, None, lang, min_chars=150), key=lambda s: (s["law_id"], s["order"]))
        for a, b in zip(pool, pool[1:]):
            if a["law_id"] == b["law_id"] and (a.get("chapter") or a.get("part")) == (b.get("chapter") or b.get("part")):
                pairs.append((lang, a, b))
    rng.shuffle(pairs)
    en_pairs = [p for p in pairs if p[0] == "en"][: n_multi // 2]
    bn_pairs = [p for p in pairs if p[0] == "bn"][: n_multi - len(en_pairs)]
    for lang, a, b in en_pairs + bn_pairs:
        plans.append({"qtype": "multi", "q_lang": lang, "sources": [a, b]})
    return plans


def build_qgen_prompts(plans: list[dict]):
    from .prompts import QGEN_SYSTEM, qgen_multi_user, qgen_user

    prompts = []
    for p in plans:
        law_name = LAWS[p["sources"][0]["law_id"]]["name_bn" if p["q_lang"] == "bn" else "name_en"]
        ps = [_as_passage(s) for s in p["sources"]]
        user = qgen_multi_user(ps[0], ps[1], law_name, p["q_lang"]) if len(ps) == 2 else qgen_user(ps[0], law_name, p["q_lang"])
        prompts.append((QGEN_SYSTEM, user))
    return prompts


def rule_filter(cands: list[dict]) -> list[dict]:
    """Cheap checks; every candidate gets a `filter_reason` ('' = kept)."""
    seen_norm: list[set] = []
    for c in cands:
        q, a = c.get("question", ""), c.get("answer", "")
        reason = ""
        if not q or not a:
            reason = "unparseable_json"
        elif not (12 <= len(q) <= 300):
            reason = "bad_length"
        elif c["q_lang"] == "bn" and bangla_ratio(q) < 0.6:
            reason = "wrong_language"
        elif c["q_lang"] == "en" and bangla_ratio(q) > 0.1:
            reason = "wrong_language"
        elif _SECTION_REF.search(q):
            reason = "mentions_section_number"
        elif _CONTEXT_REF.search(q):
            reason = "not_self_contained"
        elif len(a.split()) > 70:
            reason = "answer_too_long"
        else:
            toks = set(tokenize(q))
            if any(len(toks & s) / max(len(toks | s), 1) > 0.8 for s in seen_norm):
                reason = "near_duplicate"
            else:
                seen_norm.append(toks)
        c["filter_reason"] = reason
    return cands


def build_verify_prompts(cands: list[dict]):
    from .prompts import VERIFY_SYSTEM, verify_user

    return [(VERIFY_SYSTEM, verify_user(c["question"], c["answer"], [_as_passage(s) for s in c["_sources"]])) for c in cands]


def finalize(cands: list[dict], cfg, rng: random.Random) -> list[dict]:
    """Keep verified candidates and sample down to the per-type targets."""
    targets = {"en": cfg.n_en, "bn": cfg.n_bn, "xl_bn2en": cfg.n_xl_bn2en, "xl_en2bn": cfg.n_xl_en2bn, "multi": cfg.n_multi}
    out = []
    for qtype, n in targets.items():
        pool = [c for c in cands if c["qtype"] == qtype and c["filter_reason"] == ""]
        rng.shuffle(pool)
        for c in pool[:n]:
            out.append(c)
    return out


def to_record(c: dict, idx: int) -> dict:
    return {
        "qid": f"q{idx:04d}",
        "qtype": c["qtype"],
        "q_lang": c["q_lang"],
        "question": clean_text(c["question"]),
        "answer": clean_text(c.get("answer", "")),
        "gold_keys": sorted({s["gold_key"] for s in c.get("_sources", [])}),
        "gold_cites": [s["cite"] for s in c.get("_sources", [])],
        "source_lang": c["_sources"][0]["lang"] if c.get("_sources") else None,
        "answerable": c["qtype"] != "unanswerable",
        # Cross-lingual retrieval is scored on a single-language index:
        "index_lang": {"xl_bn2en": "en", "xl_en2bn": "bn"}.get(c["qtype"]),
        "origin": c.get("origin", "llm_generated+verified"),
    }
