// Checks the in-browser BM25 (web/search.js) against the BM25 rankings saved by the
// Kaggle run (results/retrieval_per_question.jsonl). Run: node tests/test_search.mjs
import { readFileSync } from "node:fs";
import { BM25, topK, toSections, tokenize, indexText, float16ToFloat32 } from "../web/search.js";

const root = new URL("..", import.meta.url);
const read = p => readFileSync(new URL(p, root), "utf8");
const jsonl = p => read(p).trim().split("\n").map(l => JSON.parse(l));

const chunks = jsonl("demo/chunks.jsonl");
const evalSet = Object.fromEntries(jsonl("eval/eval_set.jsonl").map(e => [e.qid, e]));
const perQ = jsonl("results/retrieval_per_question.jsonl");
let failures = 0;
const check = (cond, msg) => { console.log(`${cond ? "ok  " : "FAIL"} ${msg}`); if (!cond) failures++; };

// 1. tokenizer basics (same cases as the Python tokenizer)
check(JSON.stringify(tokenize("The President shall be elected")) === JSON.stringify(["president", "elect"]), "English stop words and light stemming");
check(tokenize("ধারা ১১৮ অনুযায়ী")[1] === "118", "Bangla digits become ASCII");

// 2. BM25 rankings vs the saved Kaggle rankings
const bm = new BM25(chunks.map(indexText));
let same5 = 0, hit5 = 0, storedHit5 = 0;
for (const r of perQ) {
  const e = evalSet[r.qid];
  const mask = e.index_lang ? chunks.map(c => c.lang === e.index_lang) : null;
  const ranked = toSections(topK(bm.scores(e.question), 200, mask), chunks, 10).map(i => chunks[i].gold_key);
  if (JSON.stringify(ranked.slice(0, 5)) === JSON.stringify(r.bm25.ranked.slice(0, 5))) same5++;
  if (e.gold_keys.some(g => ranked.slice(0, 5).includes(g))) hit5++;
  if (e.gold_keys.some(g => r.bm25.ranked.slice(0, 5).includes(g))) storedHit5++;
}
console.log(`     identical top-5 lists: ${same5}/${perQ.length}; questions with a gold section in top 5: JS ${hit5}, Kaggle ${storedHit5}`);
check(same5 / perQ.length >= 0.85, "top-5 sections match the Kaggle BM25 for at least 85% of questions (rest are score ties)");
check(Math.abs(hit5 - storedHit5) <= 3, "BM25 hit count within 3 questions of the Kaggle run");

// 3. embedding file decodes to unit vectors
const meta = JSON.parse(read("demo/emb_meta.json"));
const buf = readFileSync(new URL("demo/emb_e5small_f16.bin", root));
const emb = float16ToFloat32(new Uint16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2));
check(emb.length === meta.shape[0] * meta.shape[1] && meta.shape[0] === chunks.length, "embedding matrix shape matches the chunk count");
let norm = 0; for (let j = 0; j < meta.shape[1]; j++) norm += emb[j] * emb[j];
check(Math.abs(Math.sqrt(norm) - 1) < 0.01, "embeddings are unit length");

if (failures) { console.error(`${failures} check(s) failed`); process.exit(1); }
console.log("all search checks passed");
