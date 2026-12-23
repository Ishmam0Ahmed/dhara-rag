"""Recompute the published numbers from the published per-question files.

Standard library + pytest only, so the checks run in seconds without the models.
"""
import json
import shutil
import subprocess
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path(__file__).resolve().parents[1]


def jl(path):
    return [json.loads(l) for l in (ROOT / path).read_text(encoding="utf-8").splitlines() if l.strip()]


def js(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


RET = js("results/retrieval_metrics.json")
GEN = js("results/generation_metrics.json")
PERQ_R = jl("results/retrieval_per_question.jsonl")
PERQ_G = jl("results/generation_per_question.jsonl")
EVAL = jl("eval/eval_set.jsonl")
CHUNKS = jl("demo/chunks.jsonl")


def test_eval_set_composition():
    counts = {}
    for e in EVAL:
        counts[e["qtype"]] = counts.get(e["qtype"], 0) + 1
    assert len(EVAL) == 191
    assert counts == {"en": 60, "bn": 25, "xl_bn2en": 19, "xl_en2bn": 30, "multi": 19, "unanswerable": 38}
    assert sum(1 for e in EVAL if e["answerable"]) == 153


def test_corpus_counts():
    stats = js("corpus/corpus_stats.json")
    assert len(CHUNKS) == stats["n_chunks"] == 1702
    assert len({c["gold_key"] + ":" + c["lang"] for c in CHUNKS}) == stats["n_sections"] == 1375


@pytest.mark.parametrize("cfg", RET["configs"])
def test_retrieval_overall_recomputes(cfg):
    for metric in ("recall@1", "recall@5", "recall@10", "mrr@10"):
        got = mean(r[cfg][metric] for r in PERQ_R)
        assert got == pytest.approx(RET["overall"][cfg][metric], abs=1e-9), (cfg, metric)


def test_retrieval_by_qtype_recomputes():
    for qt, block in RET["by_qtype"].items():
        rows = [r for r in PERQ_R if r["qtype"] == qt]
        assert len(rows) == block["n"]
        for cfg in RET["configs"]:
            assert mean(r[cfg]["recall@5"] for r in rows) == pytest.approx(block[cfg]["recall@5"], abs=1e-9)


def test_recall_matches_ranked_lists():
    # recall@5 in the per-question file must follow from the ranked list and the gold keys
    for r in PERQ_R:
        gold = set(r["gold"])
        for cfg in RET["configs"]:
            hit = len(gold & set(r[cfg]["ranked"][:5])) / len(gold)
            assert hit == pytest.approx(r[cfg]["recall@5"]), (r["qid"], cfg)


def _gen(system, rows=None):
    rows = [g for g in PERQ_G if g["system"] == system] if rows is None else rows
    ans = [g for g in rows if g["answerable"]]
    una = [g for g in rows if not g["answerable"]]
    corr = [g["correct"] for g in ans if g["correct"] is not None]
    return {
        "correct_answerable": mean(corr),
        "refusal_rate_unanswerable": mean(g["refused"] for g in una),
        "hallucination_rate_unanswerable": 1 - mean(g["refused"] for g in una),
        "false_refusal_rate": mean(g["refused"] for g in ans),
    }


@pytest.mark.parametrize("system", ["rag", "no_rag"])
def test_generation_headline_recomputes(system):
    got = _gen(system)
    for k, v in got.items():
        assert v == pytest.approx(GEN[system]["ALL"][k], abs=1e-9), (system, k)


def test_rag_beats_no_rag():
    assert GEN["rag"]["ALL"]["correct_answerable"] - GEN["no_rag"]["ALL"]["correct_answerable"] > 0.4
    assert GEN["rag"]["ALL"]["hallucination_rate_unanswerable"] < GEN["no_rag"]["ALL"]["hallucination_rate_unanswerable"]


def test_rag_citations_point_into_corpus():
    cites = {c["cite"] for c in CHUNKS}
    ids = {c["chunk_id"] for c in CHUNKS}
    qa = js("demo/qa.json")
    for q in qa:
        assert all(cid in ids for cid in q["context"]), q["qid"]
        assert all(g in cites for g in q["gold"]), q["qid"]


def test_embedding_file_size():
    meta = js("demo/emb_meta.json")
    n, d = meta["shape"]
    assert n == len(CHUNKS) and d == 384
    assert (ROOT / "demo/emb_e5small_f16.bin").stat().st_size == n * d * 2


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_bm25_matches_python_run():
    out = subprocess.run(["node", str(ROOT / "tests/test_search.mjs")], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
