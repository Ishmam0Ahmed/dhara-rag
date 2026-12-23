"""Build the static demo site into docs/ (standard library only).

Embeds the evaluation numbers into scripts/site_template.html and copies the search
assets (passages, precomputed answers, e5-small passage vectors, search.js).
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs"


def js(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def jl(p):
    return [json.loads(l) for l in (ROOT / p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    evalset = {e["qid"]: e for e in jl("eval/eval_set.jsonl")}
    perq = []
    for r in jl("results/retrieval_per_question.jsonl"):
        if r["qtype"].startswith("xl_"):
            row = {"qtype": r["qtype"], "question": evalset[r["qid"]]["question"]}
            row.update({cfg: r[cfg]["recall@5"] for cfg in js("results/retrieval_metrics.json")["configs"]})
            perq.append(row)

    err = js("results/error_analysis.json")
    keep = ("qid", "qtype", "question", "gold", "reference", "answer", "retrieved", "support_rate")
    err = {k: {"count": v["count"], "examples": [{f: ex.get(f) for f in keep if f in ex} for ex in v["examples"][:4]]}
           for k, v in err.items()}

    corpus = js("corpus/corpus_stats.json")
    for a in corpus["alignment"].values():  # keep counts, drop the long id lists
        a.pop("only_en", None)
        a.pop("only_bn", None)

    counts = {}
    for e in evalset.values():
        counts[e["qtype"]] = counts.get(e["qtype"], 0) + 1

    judged = {}
    for g in jl("results/generation_per_question.jsonl"):
        if g["answerable"] and g["correct"] is not None:
            d = judged.setdefault(g["system"], {})
            d[g["qtype"]] = d.get(g["qtype"], 0) + 1
            d["ALL"] = d.get("ALL", 0) + 1

    data = {
        "judged": judged,
        "ret": js("results/retrieval_metrics.json"),
        "gen": js("results/generation_metrics.json"),
        "lat": {"retrieval": js("results/retrieval_latency.json"), "generation": js("results/generation_latency.json")},
        "err": err,
        "funnel": js("eval/eval_build_stats.json"),
        "evalCounts": counts,
        "corpus": corpus,
        "perq": perq,
    }
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (ROOT / "scripts/site_template.html").read_text(encoding="utf-8")
    assert "/*__DATA__*/null" in html
    html = html.replace("/*__DATA__*/null", blob)

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "assets").mkdir(parents=True)
    (OUT / "index.html").write_text(html, encoding="utf-8")
    (OUT / ".nojekyll").write_text("")
    for src, dst in [("demo/chunks.jsonl", "chunks.jsonl"), ("demo/qa.json", "qa.json"),
                     ("demo/emb_e5small_f16.bin", "emb_e5small_f16.bin"), ("web/search.js", "search.js")]:
        shutil.copy(ROOT / src, OUT / "assets" / dst)
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"wrote {OUT/'index.html'} ({len(html)/1024:.0f} KB) + assets; site total {size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
