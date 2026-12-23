"""Pipeline stages called from the notebook, one cell per stage.

Every stage reads/writes files under cfg.out_dir, so a crash in a late stage
never loses earlier results, and the final zip is always produced.
"""
from __future__ import annotations

import json
import platform
import random
import statistics
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import evalset as ES
from . import metrics as M
from . import prompts as P
from .chunking import chunk_sections
from .config import Config, make_config
from .corpus import alignment_report, build_corpus, load_jsonl, save_jsonl

SHOWCASE = [
    ("en", "What is the state language of Bangladesh?"),
    ("bn", "রাষ্ট্রপতি নির্বাচিত হওয়ার জন্য ন্যূনতম বয়স কত?"),
    ("en", "How many days of paid festival holiday does a worker get in a calendar year?"),
    ("bn", "একজন শ্রমিক বছরে কত দিন মজুরিসহ উৎসব ছুটি পান?"),
    ("en", "Can a child be employed in a factory in Bangladesh?"),
    ("bn", "নারী শ্রমিক কত সপ্তাহ প্রসূতি কল্যাণ সুবিধা পান?"),
    ("en", "What rights does a person who is arrested have?"),
    ("bn", "সরকারি সিকিউরিটিজের সুদ থেকে কোম্পানি করদাতার ক্ষেত্রে কত হারে উৎসে কর কাটা হয়?"),
    ("en", "Who has the power to grant pardons in Bangladesh?"),
    ("en", "What happens if another law is inconsistent with the Constitution?"),
    ("en", "What is the maximum speed limit on national highways?"),
    ("en", "How does the Income Tax Act define agricultural income?"),
]


@dataclass
class Ctx:
    cfg: Config
    t0: float = field(default_factory=time.time)
    errors: list[str] = field(default_factory=list)
    stage_times: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @property
    def out(self) -> Path:
        return self.cfg.out_dir

    def log(self, msg: str) -> None:
        line = f"[{time.time() - self.t0:7.1f}s] {msg}"
        print(line, flush=True)
        with (self.out / "run_log.txt").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save_json(self, obj, rel: str) -> None:
        p = self.out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_np_default), encoding="utf-8")

    def load_json(self, rel: str):
        return json.loads((self.out / rel).read_text(encoding="utf-8"))

    def has(self, rel: str) -> bool:
        return (self.out / rel).exists()


def _np_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def stage(name: str):
    """Decorator: time the stage, log failures, never raise (later stages check their inputs)."""

    def deco(fn):
        def wrapper(ctx: Ctx, *a, **kw):
            ctx.log(f"===== STAGE {name} =====")
            t = time.time()
            try:
                r = fn(ctx, *a, **kw)
                ctx.log(f"----- {name} done in {time.time() - t:.0f}s")
                return r
            except Exception as e:  # noqa: BLE001
                tb = traceback.format_exc()
                ctx.errors.append(f"{name}: {type(e).__name__}: {e}")
                ctx.log(f"!!!!! {name} FAILED: {type(e).__name__}: {e}\n{tb}")
            finally:
                ctx.stage_times[name] = round(time.time() - t, 1)
                ctx.save_json({"errors": ctx.errors, "stage_seconds": ctx.stage_times, **ctx.info}, "run_status.json")

        return wrapper

    return deco


# ------------------------------------------------------------------ 0. setup
def setup(fast_mode: bool, work_dir: str | None = None) -> Ctx:
    cfg = make_config(fast_mode, work_dir)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "run_log.txt").write_text("", encoding="utf-8")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    ctx = Ctx(cfg)
    env = {"python": platform.python_version(), "fast_mode": fast_mode}
    try:
        import torch
        import transformers

        env.update(torch=torch.__version__, transformers=transformers.__version__,
                   cuda=torch.cuda.is_available(),
                   gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
        try:
            import sentence_transformers

            env["sentence_transformers"] = sentence_transformers.__version__
        except Exception:  # noqa: BLE001
            pass
        torch.manual_seed(cfg.seed)
    except Exception as e:  # noqa: BLE001
        env["torch_error"] = str(e)
    ctx.info["env"] = env
    (cfg.out_dir / "config.json").write_text(cfg.to_json(), encoding="utf-8")
    ctx.log(f"Setup: {json.dumps(env)}")
    return ctx


# ------------------------------------------------------------------ 1. corpus
@stage("corpus")
def stage_corpus(ctx: Ctx) -> None:
    cfg = ctx.cfg
    sections, metas = build_corpus(cfg.cache_dir, skip=cfg.skip_sources)
    for m in metas:
        status = f"{m['n_sections_kept']} sections" if m["ok"] else f"FAILED: {m.get('error', '')[:300]}"
        ctx.log(f"  {m['law_id']}:{m['lang']} ({m['kind']}) {status} [{m['seconds']}s]")
        if not m["ok"]:
            ctx.errors.append(f"source {m['law_id']}:{m['lang']} failed")
    if not sections:
        raise RuntimeError("No sections could be downloaded from any source.")
    chunks = chunk_sections(sections, cfg.max_chunk_chars)
    save_jsonl(sections, ctx.out / "corpus/sections.jsonl")
    save_jsonl(chunks, ctx.out / "corpus/chunks.jsonl")
    align = alignment_report(sections)
    stats = {
        "sources": metas,
        "n_sections": len(sections),
        "n_chunks": len(chunks),
        "by_doc": {f"{law}:{lang}": sum(1 for s in sections if s["law_id"] == law and s["lang"] == lang)
                   for law, lang in sorted({(s["law_id"], s["lang"]) for s in sections})},
        "chunks_by_doc": {f"{law}:{lang}": sum(1 for c in chunks if c["law_id"] == law and c["lang"] == lang)
                          for law, lang in sorted({(c["law_id"], c["lang"]) for c in chunks})},
        "alignment": align,
        "section_chars_median": statistics.median(len(s["text"]) for s in sections),
        "snapshot_date": time.strftime("%Y-%m-%d"),
    }
    ctx.save_json(stats, "corpus/corpus_stats.json")
    ctx.info["corpus"] = {k: stats[k] for k in ("n_sections", "n_chunks", "by_doc", "snapshot_date")}
    ctx.log(f"  corpus: {len(sections)} sections -> {len(chunks)} chunks; {stats['by_doc']}")
    for law, a in align.items():
        ctx.log(f"  alignment {law}: en={a['en']} bn={a['bn']} both={a['both']}")


def _chunks(ctx: Ctx) -> list[dict]:
    return load_jsonl(ctx.out / "corpus/chunks.jsonl")


def _sections(ctx: Ctx) -> list[dict]:
    return load_jsonl(ctx.out / "corpus/sections.jsonl")


# ------------------------------------------------------------------- 2. index
@stage("index")
def stage_index(ctx: Ctx) -> None:
    from .retrieval import DenseEncoder

    chunks = _chunks(ctx)
    texts = [c["index_text"] for c in chunks]
    (ctx.out / "index").mkdir(parents=True, exist_ok=True)
    for key, name in (("dense", ctx.cfg.dense_model), ("small", ctx.cfg.small_dense_model)):
        t = time.time()
        enc = DenseEncoder(name)
        emb = enc.encode(texts, is_query=False, batch_size=16 if key == "dense" else 64)
        enc.close()
        np.save(ctx.out / f"index/emb_{key}.npy", emb.astype(np.float16))
        ctx.log(f"  encoded {len(texts)} chunks with {name}: {emb.shape} in {time.time() - t:.0f}s")


def _load_emb(ctx: Ctx) -> dict:
    return {k: np.load(ctx.out / f"index/emb_{k}.npy").astype(np.float32) for k in ("dense", "small")}


# ----------------------------------------------------------- 3. eval set (LLM)
@stage("evalset")
def stage_evalset(ctx: Ctx) -> None:
    from .llm import load_llm

    cfg = ctx.cfg
    rng = random.Random(cfg.seed)
    sections = _sections(ctx)
    plans = ES.plan_candidates(sections, cfg, rng)
    ctx.log(f"  planned {len(plans)} candidate questions: " +
            json.dumps({t: sum(p['qtype'] == t for p in plans) for t in sorted({p['qtype'] for p in plans})}))
    llm = load_llm(cfg.llm_candidates, cfg.batch_prompt_tokens, ctx.log)
    ctx.info["llm"] = {"name": llm.name, "mode": llm.mode, "load_seconds": llm.load_seconds}
    try:
        outs, _ = llm.generate(ES.build_qgen_prompts(plans), max_new_tokens=200, temperature=0.7, desc="qgen", seed=cfg.seed)
        cands = []
        for p, o in zip(plans, outs):
            j = ES.parse_json(o) or {}
            cands.append({"qtype": p["qtype"], "q_lang": p["q_lang"], "question": str(j.get("question", "")).strip(),
                          "answer": str(j.get("answer", "")).strip(), "_sources": p["sources"], "raw": o[:600]})
        ES.rule_filter(cands)
        to_verify = [c for c in cands if c["filter_reason"] == ""]
        vouts, _ = llm.generate(ES.build_verify_prompts(to_verify), max_new_tokens=60, desc="verify")
        for c, o in zip(to_verify, vouts):
            v = ES.parse_json(o) or {}
            c["verify"] = v
            ok = v.get("answerable") is True and v.get("answer_supported") is True and v.get("self_contained") is True
            if c["qtype"] == "multi":
                ok = ok and v.get("needs_all_passages") is True
            if not ok:
                c["filter_reason"] = "failed_llm_verification" if v else "verifier_unparseable"
    finally:
        llm.close()

    final = ES.finalize(cands, cfg, rng)
    records = [ES.to_record(c, i) for i, c in enumerate(final)]
    unans = ES.UNANSWERABLE
    if cfg.fast_mode:  # 5 English + 5 Bangla keep the smoke run short
        unans = [u for u in unans if u[0] == "en"][:5] + [u for u in unans if u[0] == "bn"][:5]
    for lang, q in unans:
        records.append({"qid": f"u{len(records):04d}", "qtype": "unanswerable", "q_lang": lang, "question": q,
                        "answer": M.REFUSAL_BN if lang == "bn" else M.REFUSAL_EN, "gold_keys": [], "gold_cites": [],
                        "source_lang": None, "answerable": False, "index_lang": None, "origin": "hand_written"})
    # Audit trail: every candidate with the reason it was kept or dropped.
    audit = [{"qtype": c["qtype"], "q_lang": c["q_lang"], "question": c["question"], "answer": c["answer"],
              "sources": [s["section_id"] for s in c["_sources"]], "filter_reason": c["filter_reason"] or "kept",
              "verify": c.get("verify")} for c in cands]
    save_jsonl(audit, ctx.out / "eval/candidates_audit.jsonl")
    save_jsonl(records, ctx.out / "eval/eval_set_prelim.jsonl")
    funnel = {}
    for c in cands:
        funnel.setdefault(c["qtype"], {}).setdefault(c["filter_reason"] or "kept", 0)
        funnel[c["qtype"]][c["filter_reason"] or "kept"] += 1
    ctx.save_json({"funnel": funnel, "n_final_generated": len(final), "n_unanswerable": len(unans)},
                  "eval/eval_build_stats.json")
    ctx.log(f"  filter funnel: {json.dumps(funnel, ensure_ascii=False)}")
    ctx.log(f"  eval set (prelim): {len(records)} questions")


# ---------------------------------------------------------------- 4. retrieval
CONFIGS = ["bm25", "dense_e5small", "dense_bgem3", "hybrid_e5small", "hybrid_bgem3", "hybrid_bgem3_rerank"]


@stage("retrieval")
def stage_retrieval(ctx: Ctx) -> None:
    from .retrieval import DenseEncoder, Ladder, Reranker, timed

    cfg = ctx.cfg
    chunks = _chunks(ctx)
    emb = _load_emb(ctx)
    ladder = Ladder(chunks, emb)
    evals = load_jsonl(ctx.out / "eval/eval_set_prelim.jsonl") if ctx.has("eval/eval_set_prelim.jsonl") else []
    show = [{"qid": f"s{i:02d}", "q_lang": l, "question": q, "qtype": "showcase"} for i, (l, q) in enumerate(SHOWCASE)]
    allq = evals + show
    questions = [q["question"] for q in allq]

    qemb = {}
    encoders = {}
    for key, name in (("dense", cfg.dense_model), ("small", cfg.small_dense_model)):
        encoders[key] = DenseEncoder(name)
        qemb[key] = encoders[key].encode(questions, is_query=True)
    reranker = Reranker(cfg.reranker_model)

    memo: dict = {}

    def run(conf: str, i: int, q: str, mask, k: int, cache: bool = True):
        key = (conf, i, None if mask is None else "masked", k)
        if cache and key in memo:
            return memo[key]
        r = _run(conf, i, q, mask, k)
        if cache:
            memo[key] = r
        return r

    def _run(conf: str, i: int, q: str, mask, k: int):
        if conf == "bm25":
            return ladder.bm25_rank(q, k, mask)
        if conf == "dense_e5small":
            return ladder.dense_rank("small", qemb["small"][i], k, mask)
        if conf == "dense_bgem3":
            return ladder.dense_rank("dense", qemb["dense"][i], k, mask)
        if conf == "hybrid_e5small":
            return ladder.hybrid_rank(q, "small", qemb["small"][i], k, mask)
        if conf == "hybrid_bgem3":
            return ladder.hybrid_rank(q, "dense", qemb["dense"][i], k, mask)
        if conf == "hybrid_bgem3_rerank":
            cand = ladder.hybrid_rank(q, "dense", qemb["dense"][i], cfg.rerank_pool, mask)
            return ladder.rerank(q, cand, reranker, k)
        raise ValueError(conf)

    # Retrieval metrics on answerable eval questions. Chunks -> unique sections.
    per_q = []
    for i, q in enumerate(allq):
        if not q.get("answerable"):
            continue
        mask = ladder.mask_for(q.get("index_lang"))
        gold = set(q["gold_keys"])
        row = {"qid": q["qid"], "qtype": q["qtype"], "q_lang": q["q_lang"], "gold": sorted(gold)}
        for conf in CONFIGS:
            ranked = ladder.to_sections(run(conf, i, q["question"], mask, 40), k=cfg.k_eval)
            row[conf] = {"ranked": ranked, **M.retrieval_scores(ranked, gold)}
        per_q.append(row)
    save_jsonl(per_q, ctx.out / "results/retrieval_per_question.jsonl")
    table = summarize_retrieval(per_q)
    ctx.save_json(table, "results/retrieval_metrics.json")

    # Latency: one query at a time (what a user feels), on up to 40 questions.
    lat = {conf: [] for conf in CONFIGS}
    sample = list(range(min(40, len(allq))))
    for i in sample:
        q = allq[i]["question"]
        for conf in CONFIGS:
            def single(conf=conf, i=i, q=q):
                if "bgem3" in conf:
                    qemb_one = encoders["dense"].encode([q], is_query=True)[0]
                    qemb["dense"][i] = qemb_one
                if "e5small" in conf:
                    qemb["small"][i] = encoders["small"].encode([q], is_query=True)[0]
                return run(conf, i, q, None, cfg.k_context, cache=False)
            _, ms = timed(single)
            lat[conf].append(ms)
    lat_summary = {c: {"p50_ms": float(np.percentile(v, 50)), "p95_ms": float(np.percentile(v, 95))} for c, v in lat.items() if v}
    ctx.save_json(lat_summary, "results/retrieval_latency.json")

    # Contexts for generation: best config (hybrid + rerank) on the FULL bilingual index.
    contexts = {}
    for i, q in enumerate(allq):
        ranked = run("hybrid_bgem3_rerank", i, q["question"], None, 40)[: cfg.k_context]
        contexts[q["qid"]] = [int(x) for x in ranked]
    ctx.save_json(contexts, "results/contexts.json")
    save_jsonl(show, ctx.out / "eval/showcase.jsonl")
    for e in encoders.values():
        e.close()
    reranker.close()
    for qtype, row in table["by_qtype"].items():
        best = max(CONFIGS, key=lambda c: row[c]["recall@5"])
        ctx.log(f"  {qtype:12s} n={row['n']:3d}  R@5: " + "  ".join(f"{c}={row[c]['recall@5']:.2f}" for c in CONFIGS) + f"  (best {best})")


def summarize_retrieval(per_q: list[dict]) -> dict:
    out = {"configs": CONFIGS, "by_qtype": {}, "overall": {}}
    groups = {"ALL": per_q}
    for r in per_q:
        groups.setdefault(r["qtype"], []).append(r)
    for g, rows in groups.items():
        entry = {"n": len(rows)}
        for conf in CONFIGS:
            entry[conf] = {m: float(np.mean([r[conf][m] for r in rows])) for m in ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")}
            entry[conf]["recall@5_ci95"] = M.bootstrap_ci([r[conf]["recall@5"] for r in rows])
        if g == "ALL":
            out["overall"] = entry
        else:
            out["by_qtype"][g] = entry
    return out


# --------------------------------------------------------------- 5. generation
@stage("generation")
def stage_generation(ctx: Ctx) -> None:
    from .llm import load_llm

    cfg = ctx.cfg
    chunks = _chunks(ctx)
    contexts = ctx.load_json("results/contexts.json")
    evals = load_jsonl(ctx.out / "eval/eval_set_prelim.jsonl")
    show = load_jsonl(ctx.out / "eval/showcase.jsonl")

    def passages(qid):
        return [chunks[i] for i in contexts[qid]]

    llm = load_llm(cfg.llm_candidates, cfg.batch_prompt_tokens, ctx.log)
    ctx.info["llm"] = {"name": llm.name, "mode": llm.mode, "load_seconds": llm.load_seconds}
    try:
        # 5a. Drop hand-written "unanswerable" questions that the corpus can in fact answer.
        unans = [q for q in evals if q["qtype"] == "unanswerable"]
        outs, _ = llm.generate([(P.UNANS_CHECK_SYSTEM, P.unans_check_user(q["question"], passages(q["qid"]))) for q in unans],
                               max_new_tokens=30, desc="unanswerable-check")
        dropped = []
        for q, o in zip(unans, outs):
            j = ES.parse_json(o) or {}
            if j.get("answerable_from_passages") is True:
                dropped.append(q["qid"])
        evals = [q for q in evals if q["qid"] not in dropped]
        save_jsonl(evals, ctx.out / "eval/eval_set.jsonl")
        ctx.log(f"  unanswerable check dropped {len(dropped)} of {len(unans)} hand-written questions: {dropped}")

        allq = evals + show
        rag_prompts = [(P.RAG_SYSTEM, P.rag_user(q["question"], passages(q["qid"]), cfg.context_chars)) for q in allq]
        rag_out, rag_sec = llm.generate(rag_prompts, max_new_tokens=cfg.max_new_tokens, desc="rag")
        norag_out, norag_sec = llm.generate([(P.NORAG_SYSTEM, P.norag_user(q["question"])) for q in evals],
                                            max_new_tokens=cfg.max_new_tokens, desc="no-rag")

        # Single-request latency (batch size 1), what a demo user would wait for.
        single = []
        for q in allq[: min(5, len(allq))]:
            t = time.time()
            llm.generate([(P.RAG_SYSTEM, P.rag_user(q["question"], passages(q["qid"]), cfg.context_chars))],
                         max_new_tokens=cfg.max_new_tokens, desc="latency")
            single.append(time.time() - t)

        answers = []
        for q, a, s in zip(allq, rag_out, rag_sec):
            answers.append({"qid": q["qid"], "system": "rag", "answer": a, "gen_seconds_amortised": s,
                            "context_chunk_ids": [chunks[i]["chunk_id"] for i in contexts[q["qid"]]]})
        for q, a, s in zip(evals, norag_out, norag_sec):
            answers.append({"qid": q["qid"], "system": "no_rag", "answer": a, "gen_seconds_amortised": s})
        save_jsonl(answers, ctx.out / "results/answers.jsonl")

        # 5b. LLM-as-judge (same model family as the generator -> reported as a limitation;
        # an independent reranker-based support check runs in the next stage).
        qmap = {q["qid"]: q for q in evals}
        judge_items = [a for a in answers if a["qid"] in qmap]
        corr_prompts = [(P.JUDGE_CORRECT_SYSTEM, P.judge_correct_user(qmap[a["qid"]]["question"], qmap[a["qid"]]["answer"], a["answer"]))
                        for a in judge_items]
        corr_out, _ = llm.generate(corr_prompts, max_new_tokens=80, desc="judge-correct")
        faith_items = [a for a in judge_items if a["system"] == "rag" and not M.is_refusal(a["answer"])]
        faith_out, _ = llm.generate([(P.JUDGE_FAITHFUL_SYSTEM, P.judge_faithful_user(a["answer"], passages(a["qid"]))) for a in faith_items],
                                    max_new_tokens=150, desc="judge-faithful")
    finally:
        llm.close()

    judg = {}
    for a, o in zip(judge_items, corr_out):
        j = ES.parse_json(o) or {}
        judg.setdefault((a["qid"], a["system"]), {})["correct"] = j.get("verdict", "unparseable")
        judg[(a["qid"], a["system"])]["correct_reason"] = j.get("reason", "")
    for a, o in zip(faith_items, faith_out):
        j = ES.parse_json(o) or {}
        judg.setdefault((a["qid"], a["system"]), {})["faithful"] = j.get("verdict", "unparseable")
        judg[(a["qid"], a["system"])]["unsupported_claims"] = j.get("unsupported_claims", [])
    save_jsonl([{"qid": k[0], "system": k[1], **v} for k, v in judg.items()], ctx.out / "results/judgments.jsonl")
    ctx.save_json({"single_request_seconds": single,
                   "rag_amortised_seconds_mean": float(np.mean(rag_sec)) if rag_sec else None,
                   "norag_amortised_seconds_mean": float(np.mean(norag_sec)) if norag_sec else None},
                  "results/generation_latency.json")


# ------------------------------------------------------- 6. independent support check
@stage("support_check")
def stage_support(ctx: Ctx) -> None:
    """Reranker-based grounding proxy: share of answer sentences whose best-matching
    retrieved passage scores >= 0.5 with the cross-encoder (a different model from the LLM judge)."""
    from .retrieval import Reranker

    chunks = {c["chunk_id"]: c for c in _chunks(ctx)}
    answers = [a for a in load_jsonl(ctx.out / "results/answers.jsonl") if a["system"] == "rag"]
    rr = Reranker(ctx.cfg.reranker_model)
    out = []
    for a in answers:
        if M.is_refusal(a["answer"]):
            continue
        sents = M.split_sentences(a["answer"])
        ps = [chunks[cid]["text"][:1500] for cid in a["context_chunk_ids"]]
        if not sents or not ps:
            continue
        best = [float(rr.score(s, ps).max()) for s in sents]
        out.append({"qid": a["qid"], "n_sentences": len(sents), "sentence_support": best,
                    "support_rate": float(np.mean([b >= 0.5 for b in best]))})
    rr.close()
    save_jsonl(out, ctx.out / "results/support_check.jsonl")
    ctx.log(f"  support check on {len(out)} answers")


# ------------------------------------------------------------------ 7. metrics
@stage("metrics")
def stage_metrics(ctx: Ctx) -> None:
    evals = load_jsonl(ctx.out / "eval/eval_set.jsonl")
    answers = load_jsonl(ctx.out / "results/answers.jsonl")
    judg = {(j["qid"], j["system"]): j for j in load_jsonl(ctx.out / "results/judgments.jsonl")}
    support = {s["qid"]: s for s in load_jsonl(ctx.out / "results/support_check.jsonl")} if ctx.has("results/support_check.jsonl") else {}
    chunks = {c["chunk_id"]: c for c in _chunks(ctx)}
    qmap = {q["qid"]: q for q in evals}
    score = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}
    fscore = {"fully_supported": 1.0, "partially_supported": 0.5, "not_supported": 0.0}

    rows = []
    for a in answers:
        q = qmap.get(a["qid"])
        if not q:
            continue
        refused = M.is_refusal(a["answer"])
        cites = M.parse_citations(a["answer"])
        gold = set(q["gold_keys"])
        ctx_keys = {chunks[c]["gold_key"] for c in a.get("context_chunk_ids", [])}
        j = judg.get((a["qid"], a["system"]), {})
        r = {
            "qid": q["qid"], "qtype": q["qtype"], "q_lang": q["q_lang"], "system": a["system"],
            "answerable": q["answerable"], "refused": refused,
            "correct": score.get(j.get("correct"), np.nan) if q["answerable"] else float(refused),
            "faithful": fscore.get(j.get("faithful"), np.nan) if (a["system"] == "rag" and not refused) else np.nan,
            "lang_match": M.language_matches(q["question"], a["answer"]) if not refused else np.nan,
            "token_f1": M.token_f1(a["answer"], q["answer"]) if q["answerable"] and not refused else np.nan,
            "n_cites": len(cites),
            "cite_hit": (float(bool(set(cites) & gold)) if q["answerable"] and not refused else np.nan),
            "cite_precision": (len(set(cites) & gold) / len(cites) if cites and q["answerable"] else np.nan),
            "cite_in_context": (len(set(cites) & ctx_keys) / len(cites) if cites and a["system"] == "rag" else np.nan),
            "retrieval_hit": (float(bool(ctx_keys & gold)) if a["system"] == "rag" and q["answerable"] else np.nan),
            "support_rate": support.get(q["qid"], {}).get("support_rate", np.nan) if a["system"] == "rag" else np.nan,
            "seconds": a.get("gen_seconds_amortised"),
        }
        rows.append(r)
    save_jsonl([{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()} for r in rows],
               ctx.out / "results/generation_per_question.jsonl")

    def agg(rs):
        def m(key):
            v = [x[key] for x in rs if x[key] is not None and not (isinstance(x[key], float) and np.isnan(x[key]))]
            return (float(np.mean(v)), len(v)) if v else (None, 0)

        ans = [x for x in rs if x["answerable"]]
        un = [x for x in rs if not x["answerable"]]
        res = {"n": len(rs)}
        for key in ("faithful", "lang_match", "token_f1", "cite_hit", "cite_precision", "cite_in_context", "retrieval_hit", "support_rate"):
            res[key] = m(key)[0]
        res["n_answerable"], res["n_unanswerable"] = len(ans), len(un)
        corr = [x["correct"] for x in ans if not np.isnan(x["correct"])]
        res["correct_answerable"] = float(np.mean(corr)) if corr else None
        res["false_refusal_rate"] = float(np.mean([x["refused"] for x in ans])) if ans else None
        res["refusal_rate_unanswerable"] = float(np.mean([x["refused"] for x in un])) if un else None
        res["hallucination_rate_unanswerable"] = (1 - res["refusal_rate_unanswerable"]) if un else None
        return res

    summary = {}
    for system in ("rag", "no_rag"):
        rs = [r for r in rows if r["system"] == system]
        summary[system] = {"ALL": agg(rs)}
        for qt in sorted({r["qtype"] for r in rs}):
            summary[system][qt] = agg([r for r in rs if r["qtype"] == qt])
    ctx.save_json(summary, "results/generation_metrics.json")

    # Error analysis: real failure examples by category (RAG only).
    examples = {"retrieval_miss": [], "wrong_or_missing_citation": [], "unsupported_claims": [],
                "false_refusal": [], "answered_unanswerable": [], "wrong_language": []}
    ansmap = {(a["qid"], a["system"]): a for a in answers}
    for r in rows:
        if r["system"] != "rag":
            continue
        q, a = qmap[r["qid"]], ansmap[(r["qid"], "rag")]
        item = {"qid": r["qid"], "qtype": r["qtype"], "question": q["question"], "gold": q["gold_cites"],
                "reference": q["answer"], "answer": a["answer"],
                "retrieved": [chunks[c]["cite"] for c in a.get("context_chunk_ids", [])],
                "judge": judg.get((r["qid"], "rag"), {})}
        if r["answerable"] and r["retrieval_hit"] == 0:
            examples["retrieval_miss"].append(item)
        elif r["answerable"] and not r["refused"] and r["cite_hit"] == 0:
            examples["wrong_or_missing_citation"].append(item)
        if r["faithful"] is not None and not (isinstance(r["faithful"], float) and np.isnan(r["faithful"])) and r["faithful"] < 1:
            examples["unsupported_claims"].append(item)
        if r["answerable"] and r["refused"]:
            examples["false_refusal"].append(item)
        if not r["answerable"] and not r["refused"]:
            examples["answered_unanswerable"].append(item)
        if r["lang_match"] is False or r["lang_match"] == 0:
            examples["wrong_language"].append(item)
    ctx.save_json({k: {"count": len(v), "examples": v[:8]} for k, v in examples.items()}, "results/error_analysis.json")
    ctx.log("  RAG    : " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary["rag"]["ALL"].items()}))
    ctx.log("  No-RAG : " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary["no_rag"]["ALL"].items()}))
