// In-browser retrieval for the Dhara demo.
// A line-by-line port of src/dhara/text.py (tokenize) and src/dhara/bm25.py, plus
// dense search over the precomputed multilingual-e5-small passage embeddings and
// reciprocal rank fusion (src/dhara/retrieval.py). Works in the browser and in Node
// (tests/test_search.mjs checks it against the rankings saved by the Kaggle run).

const BN_DIGITS = "০১২৩৪৫৬৭৮৯";
const EN_STOP = new Set(`a an the of to in on for by with and or not be is are was were shall may any such
this that these those as at from it its into under which who whom whose than then
there their them they he she his her have has had been being do does did so if no
other all each every per upon said`.split(/\s+/));
const BN_STOP = new Set(`এবং ও বা যে যাহা যাহার যাহাতে এই উক্ত কোন কোনো কোনও তাহা তাহার তাহাদের তিনি হইবে
হইয়াছে হইতে করিয়া করা করিতে করিবে হয় হইলে জন্য দ্বারা মধ্যে সহিত অথবা কিংবা না
নহে থাকিবে থাকে প্রতি সেই এমন এইরূপ উহা উহার যদি তবে কি কী`.split(/\s+/).map(s => s.normalize("NFC")));

const isBn = ch => ch >= "\u0980" && ch <= "\u09ff";

function stripZw(text) {
  text = text.replace(/[\u200b\u2060\ufeff\u00ad]/g, "");
  // ZWJ / ZWNJ only matter between two Bangla letters.
  return text.replace(/[\u200c\u200d]/g, (m, i, s) => (i > 0 && isBn(s[i - 1]) && i + 1 < s.length && isBn(s[i + 1])) ? m : "");
}

export function cleanText(text) {
  if (!text) return "";
  text = stripZw(text.normalize("NFC"));
  text = text.replace(/\u09f7/g, "\u0964").replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"').replace(/\r/g, "\n");
  text = text.replace(/[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+/g, " ");
  text = text.split("\n").map(l => l.trim()).join("\n").replace(/\n{3,}/g, "\n\n");
  return text.trim();
}

export function bnDigitsToAscii(text) {
  return text.replace(/[০-৯]/g, d => String(BN_DIGITS.indexOf(d)));
}

function lightEnStem(t) {
  for (const suf of ["ations", "ation", "ments", "ment", "ings", "ing", "ies", "ed", "es", "s"]) {
    if (t.endsWith(suf) && t.length - suf.length >= 3) return suf === "ies" ? t.slice(0, -3) + "y" : t.slice(0, -suf.length);
  }
  return t;
}

export function tokenize(text) {
  let s = bnDigitsToAscii(cleanText(text).toLowerCase()).replace(/\u0964/g, " ");
  const toks = s.match(/[\u0980-\u09ff]+|[a-z0-9]+/g) || [];
  const out = [];
  for (let t of toks) {
    if (EN_STOP.has(t) || BN_STOP.has(t)) continue;
    if (/^[\x00-\x7f]+$/.test(t) && t.length > 3) t = lightEnStem(t);
    out.push(t);
  }
  return out;
}

export function detectLang(text) {
  let bn = 0, all = 0;
  for (const ch of text) {
    if (/\p{L}|\p{M}/u.test(ch)) { all++; if (isBn(ch)) bn++; }
  }
  return all && bn / all >= 0.5 ? "bn" : "en";
}

export class BM25 {
  constructor(texts, k1 = 1.5, b = 0.75) {
    this.k1 = k1; this.b = b; this.n = texts.length;
    this.docLen = new Float32Array(this.n);
    this.postings = new Map();
    const df = new Map();
    texts.forEach((t, i) => {
      const tf = new Map();
      for (const tok of tokenize(t)) tf.set(tok, (tf.get(tok) || 0) + 1);
      let len = 0;
      for (const [tok, f] of tf) {
        len += f;
        df.set(tok, (df.get(tok) || 0) + 1);
        if (!this.postings.has(tok)) this.postings.set(tok, []);
        this.postings.get(tok).push([i, f]);
      }
      this.docLen[i] = len;
    });
    this.avgdl = this.docLen.reduce((a, b) => a + b, 0) / Math.max(1, this.n);
    this.idf = new Map();
    for (const [tok, f] of df) this.idf.set(tok, Math.log(1 + (this.n - f + 0.5) / (f + 0.5)));
  }
  scores(query) {
    const s = new Float32Array(this.n);
    for (const t of new Set(tokenize(query))) {
      const post = this.postings.get(t);
      if (!post) continue;
      const idf = this.idf.get(t);
      for (const [i, tf] of post) {
        const denom = tf + this.k1 * (1 - this.b + this.b * this.docLen[i] / this.avgdl);
        s[i] += idf * tf * (this.k1 + 1) / denom;
      }
    }
    return s;
  }
}

// Indices sorted by score (descending, ties by index), optionally limited to one language.
export function topK(scores, k, mask = null) {
  const idx = [];
  for (let i = 0; i < scores.length; i++) if (!mask || mask[i]) idx.push(i);
  idx.sort((a, b) => (scores[b] - scores[a]) || (a - b));
  return idx.slice(0, k);
}

export function rrf(rankings, k = 60, top = 100) {
  const sc = new Map();
  for (const r of rankings) r.slice(0, top).forEach((idx, rank) => sc.set(idx, (sc.get(idx) || 0) + 1 / (k + rank + 1)));
  return [...sc.keys()].sort((a, b) => sc.get(b) - sc.get(a));
}

// Collapse chunk indices to unique sections (gold_key), keeping the first chunk of each.
export function toSections(ranked, chunks, k) {
  const out = [], seen = new Set();
  for (const i of ranked) {
    const g = chunks[i].gold_key;
    if (!seen.has(g)) { seen.add(g); out.push(i); }
    if (out.length >= k) break;
  }
  return out;
}

// Dense scores: embeddings is a Float32Array of n*dim (unit vectors), q a unit vector.
export function denseScores(emb, dim, q) {
  const n = emb.length / dim, s = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let acc = 0; const o = i * dim;
    for (let j = 0; j < dim; j++) acc += emb[o + j] * q[j];
    s[i] = acc;
  }
  return s;
}

export function float16ToFloat32(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    out[i] = e === 0 ? s * Math.pow(2, -14) * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024);
  }
  return out;
}

export function indexText(c) {
  return `${c.header}\n${c.part || ""} ${c.chapter || ""}\n${c.text}`.trim();
}
