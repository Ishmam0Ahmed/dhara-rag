"""Run configuration. FAST_MODE gives a ~10-15 minute smoke run; full mode is the real experiment."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

# law_id -> display names and citation prefix. Citation keys look like
# "[Labour Act §27]" or "[Constitution Art. 7]" in every answer language.
LAWS = {
    "constitution": {"name_en": "Constitution of Bangladesh", "name_bn": "গণপ্রজাতন্ত্রী বাংলাদেশের সংবিধান",
                      "cite": "Constitution Art. {no}", "unit_en": "Article", "unit_bn": "অনুচ্ছেদ"},
    "labour": {"name_en": "Bangladesh Labour Act, 2006", "name_bn": "বাংলাদেশ শ্রম আইন, ২০০৬",
               "cite": "Labour Act §{no}", "unit_en": "Section", "unit_bn": "ধারা"},
    "income_tax": {"name_en": "Income Tax Act, 2023", "name_bn": "আয়কর আইন, ২০২৩",
                   "cite": "Income Tax Act §{no}", "unit_en": "Section", "unit_bn": "ধারা"},
}

# Where each document comes from.
SOURCES = [
    {"law_id": "constitution", "lang": "en", "kind": "bdlaws", "act_id": 367},
    {"law_id": "constitution", "lang": "bn", "kind": "bdlaws", "act_id": 957},
    {"law_id": "labour", "lang": "bn", "kind": "bdlaws", "act_id": 952},
    {"law_id": "income_tax", "lang": "bn", "kind": "bdlaws", "act_id": 1429},
    {"law_id": "income_tax", "lang": "en", "kind": "pdf",
     "url": "https://nbr.gov.bd/uploads/acts/Income_tax_act_2023.pdf",
     "note": "Authentic English Text, SRO No-404-Law/2025 (16 Oct 2025)"},
]


@dataclass
class Config:
    fast_mode: bool = True
    seed: int = 42
    work_dir: Path = Path("/kaggle/working")
    cache_dir: Path = Path("/kaggle/working/_cache")

    # models
    llm_candidates: list[str] = field(default_factory=lambda: ["Qwen/Qwen3-8B", "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-4B"])
    dense_model: str = "BAAI/bge-m3"
    small_dense_model: str = "intfloat/multilingual-e5-small"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # corpus / chunking
    max_chunk_chars: int = 1800
    skip_sources: list[str] = field(default_factory=list)  # e.g. ["income_tax:bn"]

    # retrieval
    k_eval: int = 10
    rerank_pool: int = 30
    k_context: int = 5
    context_chars: int = 1500

    # eval set targets (after filtering)
    n_en: int = 60
    n_bn: int = 60
    n_xl_bn2en: int = 40
    n_xl_en2bn: int = 30
    n_multi: int = 30
    oversample: float = 1.7

    # generation
    max_new_tokens: int = 320
    batch_prompt_tokens: int = 24000  # token budget per generation batch

    def apply_fast_mode(self) -> "Config":
        if self.fast_mode:
            self.llm_candidates = ["Qwen/Qwen3-1.7B", "Qwen/Qwen2.5-1.5B-Instruct"]
            self.skip_sources = ["income_tax:bn"]  # the biggest page (~4 min to download)
            self.n_en, self.n_bn, self.n_xl_bn2en, self.n_xl_en2bn, self.n_multi = 8, 8, 6, 4, 4
            self.oversample = 1.5
            self.max_new_tokens = 200
        return self

    @property
    def out_dir(self) -> Path:
        return self.work_dir / "dhara_outputs"

    def to_json(self) -> str:
        d = asdict(self)
        return json.dumps({k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}, indent=2, ensure_ascii=False)


def make_config(fast_mode: bool, work_dir: str | None = None) -> Config:
    work = Path(work_dir or os.environ.get("DHARA_WORK_DIR", "/kaggle/working"))
    cfg = Config(fast_mode=fast_mode, work_dir=work, cache_dir=work / "_cache").apply_fast_mode()
    # Local test hooks (used by scripts/local_smoke_test.py, never on Kaggle).
    if os.environ.get("DHARA_TEST_MODELS"):
        tm = json.loads(os.environ["DHARA_TEST_MODELS"])
        cfg.llm_candidates = tm.get("llm", cfg.llm_candidates)
        cfg.dense_model = tm.get("dense", cfg.dense_model)
        cfg.small_dense_model = tm.get("small_dense", cfg.small_dense_model)
        cfg.reranker_model = tm.get("reranker", cfg.reranker_model)
    return cfg


def citation_key(law_id: str, section_no: str) -> str:
    return LAWS[law_id]["cite"].format(no=section_no)
