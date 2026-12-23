"""Charts, demo assets, the RESULTS SUMMARY block and the outputs zip."""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

from .corpus import load_jsonl, save_jsonl
from .run import CONFIGS, Ctx, stage

# Validated categorical palette (light mode), used in this fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
PRETTY = {"bm25": "BM25", "dense_e5small": "Dense e5-small", "dense_bgem3": "Dense BGE-M3",
          "hybrid_e5small": "Hybrid (BM25+e5-small)", "hybrid_bgem3": "Hybrid (BM25+BGE-M3)",
          "hybrid_bgem3_rerank": "Hybrid + reranker"}
QTYPE_LABEL = {"en": "English", "bn": "Bangla", "xl_bn2en": "Bangla→English", "xl_en2bn": "English→Bangla", "multi": "Multi-section"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_retrieval(table: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    qtypes = [q for q in QTYPE_LABEL if q in table["by_qtype"]]
    fig, ax = plt.subplots(figsize=(10, 4.4), dpi=150)
    n = len(CONFIGS)
    width = 0.8 / n
    x = np.arange(len(qtypes))
    for k, conf in enumerate(CONFIGS):
        vals = [table["by_qtype"][q][conf]["recall@5"] for q in qtypes]
        ax.bar(x + (k - (n - 1) / 2) * width, vals, width * 0.88, color=SERIES[k], label=PRETTY[conf])
    ax.set_xticks(x, [f"{QTYPE_LABEL[q]}\n(n={table['by_qtype'][q]['n']})" for q in qtypes], color=TEXT)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall@5 (gold section in top 5)", color=TEXT2)
    ax.set_title("Retriever ladder: Recall@5 by question type", color=TEXT, loc="left", fontsize=12)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def chart_rag_vs_norag(gen: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [("correct_answerable", "Answer correctness\n(answerable Qs)"),
               ("cite_hit", "Cites a gold section\n(answered Qs)"),
               ("refusal_rate_unanswerable", "Correctly refuses\n(unanswerable Qs)"),
               ("false_refusal_rate", "False refusals\n(answerable Qs, lower is better)")]
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    x = np.arange(len(metrics))
    for k, (system, label) in enumerate((("no_rag", "LLM without retrieval"), ("rag", "RAG (hybrid + reranker)"))):
        vals = [gen[system]["ALL"].get(m) or 0 for m, _ in metrics]
        bars = ax.bar(x + (k - 0.5) * 0.38, vals, 0.34, color=SERIES[k], label=label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.0%}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [l for _, l in metrics], color=TEXT, fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_title("What retrieval changes", color=TEXT, loc="left", fontsize=12)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def chart_latency(lat: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    confs = [c for c in CONFIGS if c in lat]
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    y = np.arange(len(confs))
    ax.barh(y, [lat[c]["p50_ms"] for c in confs], 0.6, color=SERIES[0])
    for i, c in enumerate(confs):
        ax.text(lat[c]["p50_ms"], i, f"  {lat[c]['p50_ms']:.0f} ms (p95 {lat[c]['p95_ms']:.0f})", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [PRETTY[c] for c in confs], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("Median retrieval latency per query (ms, Kaggle GPU)", color=TEXT2)
    ax.set_title("Retrieval latency", color=TEXT, loc="left", fontsize=12)
    _style(ax)
    ax.xaxis.grid(True, color=GRID)
    ax.yaxis.grid(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


@stage("report")
def stage_report(ctx: Ctx) -> None:
    fig = ctx.out / "figures"
    fig.mkdir(exist_ok=True)
    if ctx.has("results/retrieval_metrics.json"):
        chart_retrieval(ctx.load_json("results/retrieval_metrics.json"), fig / "retrieval_recall5.png")
    if ctx.has("results/generation_metrics.json"):
        chart_rag_vs_norag(ctx.load_json("results/generation_metrics.json"), fig / "rag_vs_norag.png")
    if ctx.has("results/retrieval_latency.json"):
        chart_latency(ctx.load_json("results/retrieval_latency.json"), fig / "retrieval_latency.png")
    export_demo_assets(ctx)


def export_demo_assets(ctx: Ctx) -> None:
    """Files the static GitHub Pages demo needs (in-browser BM25 + e5-small, precomputed answers)."""
    d = ctx.out / "demo_assets"
    d.mkdir(exist_ok=True)
    chunks = load_jsonl(ctx.out / "corpus/chunks.jsonl")
    slim = [{k: c[k] for k in ("chunk_id", "gold_key", "law_id", "lang", "section_no", "title", "cite", "header", "text", "url")}
            for c in chunks]
    save_jsonl(slim, d / "chunks.jsonl")
    if ctx.has("index/emb_small.npy"):
        emb = np.load(ctx.out / "index/emb_small.npy").astype(np.float16)
        emb.tofile(d / "emb_e5small_f16.bin")
        (d / "emb_meta.json").write_text(json.dumps({"model": ctx.cfg.small_dense_model, "shape": list(emb.shape),
                                                     "dtype": "float16", "query_prefix": "query: "}), encoding="utf-8")
    if ctx.has("results/answers.jsonl"):
        qs = {}
        for f in ("eval/eval_set.jsonl", "eval/showcase.jsonl"):
            if ctx.has(f):
                for q in load_jsonl(ctx.out / f):
                    qs[q["qid"]] = q
        judg = {(j["qid"], j["system"]): j for j in load_jsonl(ctx.out / "results/judgments.jsonl")} if ctx.has("results/judgments.jsonl") else {}
        qa = []
        for a in load_jsonl(ctx.out / "results/answers.jsonl"):
            if a["system"] != "rag" or a["qid"] not in qs:
                continue
            q = qs[a["qid"]]
            qa.append({"qid": a["qid"], "qtype": q.get("qtype"), "lang": q.get("q_lang"), "question": q["question"],
                       "answer": a["answer"], "context_chunk_ids": a.get("context_chunk_ids", []),
                       "gold_cites": q.get("gold_cites", []), "judge": judg.get((a["qid"], "rag"), {})})
        (d / "qa.json").write_text(json.dumps(qa, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------- summary & zip
def _fmt(v, pct=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "  -  "
    return f"{v:.1%}" if pct else f"{v:.3f}"


def results_summary(ctx: Ctx) -> str:
    L = ["=" * 30 + " DHARA-RAG RESULTS SUMMARY " + "=" * 30]
    status = ctx.load_json("run_status.json") if ctx.has("run_status.json") else {}
    L.append(f"mode: {'FAST' if ctx.cfg.fast_mode else 'FULL'} | env: {json.dumps(status.get('env', {}))}")
    L.append(f"llm: {json.dumps(status.get('llm', {}))}")
    L.append(f"stage seconds: {json.dumps(status.get('stage_seconds', {}))}")
    L.append(f"errors: {status.get('errors') or 'none'}")
    if ctx.has("corpus/corpus_stats.json"):
        cs = ctx.load_json("corpus/corpus_stats.json")
        L.append(f"\n[corpus] snapshot {cs['snapshot_date']}: {cs['n_sections']} sections, {cs['n_chunks']} chunks")
        L.append(f"  sections by doc: {cs['by_doc']}")
        L.append(f"  chunks by doc:   {cs['chunks_by_doc']}")
        for s in cs["sources"]:
            L.append(f"  source {s['law_id']}:{s['lang']} ok={s['ok']} kept={s.get('n_sections_kept')} "
                     f"secs={s['seconds']} from={s.get('fetched_from', '')} {('ERR ' + s.get('error', '')[:150]) if not s['ok'] else ''}")
            if s.get("pdf_stats"):
                L.append(f"    pdf_stats: {s['pdf_stats']}")
        L.append(f"  alignment: { {k: (v['en'], v['bn'], v['both']) for k, v in cs['alignment'].items()} } (en, bn, both)")
    if ctx.has("eval/eval_build_stats.json"):
        es = ctx.load_json("eval/eval_build_stats.json")
        L.append(f"\n[eval set] funnel: {json.dumps(es['funnel'], ensure_ascii=False)}")
    if ctx.has("eval/eval_set.jsonl"):
        ev = load_jsonl(ctx.out / "eval/eval_set.jsonl")
        counts = {}
        for q in ev:
            counts[q["qtype"]] = counts.get(q["qtype"], 0) + 1
        L.append(f"  final eval set: {len(ev)} questions {counts}")
    if ctx.has("results/retrieval_metrics.json"):
        t = ctx.load_json("results/retrieval_metrics.json")
        L.append("\n[retrieval] section-level, k=10 (cross-lingual rows use a single-language index)")
        head = f"  {'qtype':14s}{'n':>4s} " + "".join(f"{c[:18]:>20s}" for c in CONFIGS)
        for metric in ("recall@5", "mrr@10", "ndcg@10", "recall@1"):
            L.append(f"  -- {metric}")
            L.append(head)
            for g, row in [("ALL", t["overall"])] + list(t["by_qtype"].items()):
                L.append(f"  {g:14s}{row['n']:>4d} " + "".join(f"{_fmt(row[c][metric]):>20s}" for c in CONFIGS))
        L.append("  recall@5 95% CI (ALL): " + ", ".join(f"{c}={tuple(round(x, 3) for x in t['overall'][c]['recall@5_ci95'])}" for c in CONFIGS))
    if ctx.has("results/retrieval_latency.json"):
        lat = ctx.load_json("results/retrieval_latency.json")
        L.append("  latency p50/p95 ms: " + ", ".join(f"{c}={v['p50_ms']:.0f}/{v['p95_ms']:.0f}" for c, v in lat.items()))
    if ctx.has("results/generation_metrics.json"):
        g = ctx.load_json("results/generation_metrics.json")
        keys = ["n", "correct_answerable", "faithful", "support_rate", "cite_hit", "cite_precision", "cite_in_context",
                "retrieval_hit", "lang_match", "token_f1", "false_refusal_rate", "refusal_rate_unanswerable", "hallucination_rate_unanswerable"]
        L.append("\n[generation] judge = same LLM (see limitations); support_rate = reranker proxy")
        for system in ("rag", "no_rag"):
            L.append(f"  -- {system}")
            L.append(f"  {'group':14s}" + "".join(f"{k[:14]:>15s}" for k in keys))
            for grp, row in g[system].items():
                L.append(f"  {grp:14s}" + "".join(f"{(str(row.get(k)) if k == 'n' else _fmt(row.get(k))):>15s}" for k in keys))
    if ctx.has("results/generation_latency.json"):
        gl = ctx.load_json("results/generation_latency.json")
        L.append(f"  generation latency: single-request s={[round(x, 1) for x in gl['single_request_seconds']]}, "
                 f"amortised rag={_fmt(gl['rag_amortised_seconds_mean'])}s no-rag={_fmt(gl['norag_amortised_seconds_mean'])}s")
    if ctx.has("results/error_analysis.json"):
        ea = ctx.load_json("results/error_analysis.json")
        L.append(f"\n[error analysis] counts: { {k: v['count'] for k, v in ea.items()} }")
    if ctx.has("eval/showcase.jsonl") and ctx.has("results/answers.jsonl"):
        show = {q["qid"]: q for q in load_jsonl(ctx.out / "eval/showcase.jsonl")}
        L.append("\n[showcase answers]")
        for a in load_jsonl(ctx.out / "results/answers.jsonl"):
            if a["qid"] in show and a["system"] == "rag":
                L.append(f"  Q: {show[a['qid']]['question']}\n  A: {a['answer'][:400]}")
    L.append("=" * 87)
    return "\n".join(L)


def finish(ctx: Ctx) -> Path:
    summary = results_summary(ctx)
    (ctx.out / "RESULTS_SUMMARY.txt").write_text(summary, encoding="utf-8")
    shutil.copy(ctx.out / "run_log.txt", ctx.out / "run_log_final.txt")
    zpath = ctx.cfg.work_dir / "dhara_rag_outputs.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ctx.out.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(ctx.out.parent))
    print(summary)
    print(f"\nZIP: {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")
    return zpath
