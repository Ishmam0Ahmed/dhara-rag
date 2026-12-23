# Dhara (ধারা): bilingual RAG over Bangladeshi law

Ask a question about the Constitution, the Labour Act 2006 or the Income Tax Act 2023 of Bangladesh, in **Bangla or English**. Dhara retrieves the sections that answer it and Qwen3-8B answers **only from those sections, citing them**. The whole pipeline (scrape, chunk, index, write an evaluation set, retrieve, generate, judge) runs in one Kaggle notebook. Every number below is recomputed by `pytest` from the per-question result files in this repo.

**[Live demo →](https://ishmam0ahmed.github.io/dhara-rag/)**: search all 1,702 passages in your browser (BM25, plus multilingual-e5-small via transformers.js), and compare the model's answers with and without retrieval on the 203 evaluated questions.

*ধারা* means both a **section** of an Act and a **stream**. Answers here are meant to flow from the source text, not from the model's memory.

---

## Results

| | with retrieval (RAG) | without (same model) |
|---|---|---|
| Answerable questions judged correct | **82.3%** | 36.8% |
| Answer cites the section the question came from | **90.1%** | 2.8% |
| Invents an answer when the law isn't in the library | **21.1%** | 81.6% |
| Refuses a question it could answer | 0.7% | 6.5% |
| Answers in the asker's language | 99.4% | 81.0% |
| Seconds per answer (batched, 2×T4) | 12.3 | 2.3 |

191 questions (153 answerable, 38 about laws that are not in the corpus). Judge = Qwen3-8B against a reference answer; 30 RAG judgments that could not be parsed are excluded, not counted as correct.

![RAG vs no-RAG](results/figures/rag_vs_norag.webp)

### Retrieval: six retrievers, five kinds of question (Recall@5)

| retriever | English | Bangla | EN → Bangla law | Bangla → EN law | multi-section | **all (153)** | p50 latency |
|---|---|---|---|---|---|---|---|
| BM25 | 0.95 | 0.92 | **0.00** | 0.11 | 0.76 | 0.63 | 0.4 ms |
| multilingual-e5-small | 0.92 | 0.92 | 0.77 | 0.68 | 0.74 | 0.84 | 14 ms |
| bge-m3 | 0.98 | 0.96 | 0.87 | **0.95** | **0.87** | **0.94** | 31 ms |
| e5-small + BM25 (RRF) | 0.93 | 0.96 | 0.33 | 0.16 | 0.82 | 0.71 | 18 ms |
| bge-m3 + BM25 (RRF) | 0.97 | 0.96 | 0.20 | 0.26 | 0.84 | 0.71 | 33 ms |
| bge-m3 + BM25 + bge-reranker-v2-m3 | **1.00** | 0.96 | **0.90** | 0.84 | 0.84 | 0.93 | 580 ms |

![Retriever ladder](results/figures/retrieval_recall5.webp)

What this shows:

- **Keyword search cannot cross languages.** BM25 is excellent within one language (0.95 / 0.92) and finds nothing when an English question has to reach a Bangla-only law (the Labour Act has no English text in the corpus).
- **Naive hybrid search hurts.** Fusing BM25 into a dense ranking with RRF drags cross-lingual recall from 0.87 to 0.20: BM25's confident wrong same-language hits outvote the right answer. A cross-encoder reranker over the fused pool repairs it (0.90), which is why generation uses `bge-m3 + BM25 + rerank`, top 5.
- **Plain bge-m3 is the best value**: 0.94 overall at 31 ms, versus 0.93 at 580 ms with the reranker.
- **Bangla → English is the weakest generation case.** Retrieval finds the section 84% of the time, but the judge's output was unreadable for 16 of the 19 RAG answers, so the per-type correctness (1 of 3) is too small a sample to read anything into.

### Where it goes wrong (error analysis)

| folder | count | what happened |
|---|---|---|
| says more than the text | 44 / 153 | section found, but some sentences are not entailed by it (reranker support score) |
| wrong citation | 8 / 153 | cites a different section than the one the question came from |
| answered the unanswerable | 8 / 38 | answers a question about a law not in the corpus, sometimes citing an unrelated section |
| retrieval miss | 7 / 153 | the right section was not in the top 5 |
| false refusal | 1 / 153 | says "I can't find this" when the answer was in context |
| wrong language | 1 / 191 | answers in the other language |

The biggest problem is not retrieval but **over-generation**: the model adds detail the section doesn't support. Examples of every category are in `results/error_analysis.json` and in the "Case files" section of the demo.

---

## How it works

```
bdlaws.minlaw.gov.bd (HTML) ─┐
NBR Income Tax PDF (English) ┴─► sections (1,375) ─► passages (1,702, with Act / part / chapter / section)
                                                    │
     ┌──────────────── BM25 (custom Bangla+English tokenizer)
     ├──────────────── dense: multilingual-e5-small, bge-m3
     ├──────────────── RRF hybrids
     └──────────────── + bge-reranker-v2-m3 over the top 30
                                                    │ top 5 passages
                                         Qwen3-8B (fp16, 2×T4): answer only from context,
                                         cite [Act §n], or say "I can't find this in the documents."
                                                    │
                     judge (correct / faithful) · citation checks · reranker support check · latency
```

**Corpus** (snapshot 22 Dec 2026): Constitution (English + Bangla, 166 articles each), Labour Act 2006 (Bangla, 368 sections), Income Tax Act 2023 (Bangla 348 sections; authentic English text, SRO 404-Law/2025, 327 sections). Omitted/unnumbered sections are dropped; every passage keeps its legal address so a citation always resolves to a real clause.

**Evaluation set**: the LLM drafted questions from real sections, and drafts were discarded if the JSON was broken, if the question gave away the section number, or if a second pass could not verify the answer from the section. Result: 60 English, 25 Bangla, 30 English→Bangla-law, 19 Bangla→English-law, 19 multi-section, plus 38 unanswerable questions about laws outside the corpus (Penal Code, passports, marriage registration…). Counts per filter are in `eval/eval_build_stats.json`.

## Honest limitations

- **The judge is the same model** as the generator; self-grading is usually lenient.
- **"Support rate" is a proxy**: reranker entailment scores, not human annotation.
- **Synthetic questions** written from the same sections they test are easier to retrieve than real users' questions.
- **Small corpus, one date.** Three Acts; later amendments are not included. Part headings in the English Income Tax PDF are partly mis-parsed (the demo hides them).
- **Not legal advice.** Always read the official text (linked on every passage in the demo).

## Repository

```
notebooks/dhara_rag.ipynb     the full pipeline (Kaggle, 2×T4, ~2 h; FAST_MODE for a quick dry run)
src/dhara/                    the package the notebook writes: scrape, pdf_extract, chunking, bm25,
                              retrieval, llm, prompts, evalset, metrics, run, report
results/                      metrics, per-question retrieval/generation/judgments, error analysis,
                              latency, config, run log summary, figures
eval/                         evaluation set, showcase questions, build stats, candidate audit
corpus/corpus_stats.json      provenance: source URLs, SHA-1 of each download, section alignment
demo/                         passages, precomputed answers, e5-small passage vectors (float16) for the site
web/search.js                 JavaScript port of the tokenizer + BM25, dense search, RRF (used by the site)
scripts/build_site.py         builds the GitHub Pages site into docs/ (standard library only)
tests/                        recompute every published metric; check the browser BM25 against the Kaggle run
```

## Reproduce

```bash
pip install pytest
pytest -q                      # recomputes retrieval + generation metrics from the per-question files
node tests/test_search.mjs     # browser BM25 gives the same top 5 as the Python run (135/153; rest are ties)
python scripts/build_site.py   # writes docs/; serve with: python -m http.server -d docs
```

To rerun the experiment: open `notebooks/dhara_rag.ipynb` on Kaggle with 2×T4 GPUs and internet on, run once with `FAST_MODE = True` to check everything works, then with `FAST_MODE = False` (about 2 hours).

## Stack

Python · sentence-transformers (bge-m3, multilingual-e5-small, bge-reranker-v2-m3) · Hugging Face Transformers (Qwen3-8B) · PyMuPDF · BeautifulSoup · NumPy · transformers.js · GitHub Actions + Pages

---

Laws © Government of the People's Republic of Bangladesh, from [bdlaws.minlaw.gov.bd](http://bdlaws.minlaw.gov.bd/) and [nbr.gov.bd](https://nbr.gov.bd/). Code under the MIT License. Built by [Ishmam Ahmed](https://github.com/Ishmam0Ahmed).
