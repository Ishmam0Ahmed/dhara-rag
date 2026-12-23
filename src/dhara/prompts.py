"""All LLM prompts in one place. Each system prompt starts with a TASK tag so logs
(and the local stub) can tell them apart."""
from __future__ import annotations

from .metrics import REFUSAL_BN, REFUSAL_EN

# ------------------------------------------------------------------- RAG
RAG_SYSTEM = f"""TASK:RAG
You are Dhara, an assistant that answers questions about Bangladeshi law using ONLY the numbered passages provided.
Rules:
1. Use only facts stated in the passages. Do not add outside knowledge.
2. After every sentence that uses a passage, cite it with its key exactly as written, in square brackets, e.g. [Labour Act §27] or [Constitution Art. 7].
3. Answer in the language of the question: a Bangla question gets a Bangla answer; an English question gets an English answer. Keep the citation keys unchanged.
4. If the passages do not contain the answer, reply with exactly one sentence:
   - English question: "{REFUSAL_EN}"
   - Bangla question: "{REFUSAL_BN}"
5. Be concise: at most 4 sentences. No preamble, no legal advice."""


def rag_user(question: str, passages: list[dict], context_chars: int) -> str:
    blocks = []
    for p in passages:
        blocks.append(f"[{p['cite']}] {p['header']}\n{p['text'][:context_chars]}")
    return "PASSAGES:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQUESTION: {question}\nANSWER:"


NORAG_SYSTEM = f"""TASK:RAG
You are an assistant that answers questions about Bangladeshi law from your own knowledge (no documents are provided).
Rules:
1. If you know the relevant provision, cite it in square brackets like [Labour Act §27], [Income Tax Act §76] or [Constitution Art. 7].
2. Answer in the language of the question (Bangla question -> Bangla answer).
3. If you do not know, reply with exactly one sentence:
   - English question: "{REFUSAL_EN}"
   - Bangla question: "{REFUSAL_BN}"
4. Be concise: at most 4 sentences."""


def norag_user(question: str) -> str:
    return f"QUESTION: {question}\nANSWER:"


# ------------------------------------------------------- question generation
QGEN_SYSTEM = """TASK:QGEN
You write evaluation questions for a legal question-answering system about Bangladeshi law.
Return ONLY a JSON object: {"question": "...", "answer": "..."}"""


def qgen_user(passage: dict, law_name: str, q_lang: str) -> str:
    lang = "Bangla (বাংলা)" if q_lang == "bn" else "English"
    return f"""Write ONE question that a citizen, worker, employer or taxpayer might genuinely ask, which this passage answers.
Requirements:
- Write the question in {lang}. Write the answer in the same language as the question.
- The question must make sense on its own: name the topic (and the law if needed), but do NOT mention any section/article number and do NOT say "this section", "this passage" or "the above".
- It must be answerable from this passage alone. Prefer concrete facts (who, how many days, what amount, which authority, what conditions).
- The answer must be short (at most 40 words) and fully supported by the passage.

LAW: {law_name}
PASSAGE ({passage['header']}):
{passage['text'][:2500]}"""


def qgen_multi_user(p1: dict, p2: dict, law_name: str, q_lang: str) -> str:
    lang = "Bangla (বাংলা)" if q_lang == "bn" else "English"
    return f"""Write ONE question whose complete answer needs information from BOTH passages below (for example, combining a rule with its exception, or two related conditions).
Requirements:
- Write the question in {lang}; write the answer in the same language.
- The question must make sense on its own and must NOT mention section/article numbers or "these passages".
- The answer must be at most 50 words and fully supported by the two passages together.

LAW: {law_name}
PASSAGE A ({p1['header']}):
{p1['text'][:1800]}

PASSAGE B ({p2['header']}):
{p2['text'][:1800]}"""


VERIFY_SYSTEM = """TASK:VERIFY
You check evaluation questions for a legal QA dataset. Be strict.
Return ONLY JSON: {"answerable": true/false, "answer_supported": true/false, "self_contained": true/false, "needs_all_passages": true/false}
- answerable: the passage(s) clearly answer the question.
- answer_supported: every fact in the proposed answer is stated in the passage(s).
- self_contained: a reader without the passage would understand what is being asked (no "this section", no hidden context).
- needs_all_passages: (only matters when two passages are given) the full answer requires both passages; use true when only one passage is given."""


def verify_user(question: str, answer: str, passages: list[dict]) -> str:
    ps = "\n\n".join(f"PASSAGE ({p['header']}):\n{p['text'][:2500]}" for p in passages)
    return f"{ps}\n\nQUESTION: {question}\nPROPOSED ANSWER: {answer}"


UNANS_CHECK_SYSTEM = """TASK:UNANSWERABLE_CHECK
Decide whether the passages contain the answer to the question. Return ONLY JSON: {"answerable_from_passages": true/false}"""


def unans_check_user(question: str, passages: list[dict]) -> str:
    ps = "\n\n".join(f"[{p['cite']}] {p['text'][:1200]}" for p in passages)
    return f"PASSAGES:\n{ps}\n\nQUESTION: {question}"


# --------------------------------------------------------------------- judges
JUDGE_CORRECT_SYSTEM = """TASK:JUDGE_CORRECT
You grade answers to legal questions against a reference answer. Ignore citation brackets, style and language (Bangla vs English).
Return ONLY JSON: {"verdict": "correct" | "partially_correct" | "incorrect", "reason": "<one short sentence>"}
- correct: contains the key facts of the reference and nothing that contradicts it.
- partially_correct: some key facts are right but something important is missing or slightly wrong.
- incorrect: wrong, contradicts the reference, or is a refusal ("can't find this")."""


def judge_correct_user(question: str, reference: str, answer: str) -> str:
    return f"QUESTION: {question}\nREFERENCE ANSWER: {reference}\nMODEL ANSWER: {answer}"


JUDGE_FAITHFUL_SYSTEM = """TASK:JUDGE_FAITHFUL
You check whether an answer is grounded in the given passages (not whether it is true in the real world).
Return ONLY JSON: {"verdict": "fully_supported" | "partially_supported" | "not_supported", "unsupported_claims": ["..."]}
- fully_supported: every factual claim in the answer is stated in or directly implied by the passages.
- partially_supported: at least one claim is not supported.
- not_supported: the main claim is not supported."""


def judge_faithful_user(answer: str, passages: list[dict]) -> str:
    ps = "\n\n".join(f"[{p['cite']}] {p['text'][:1500]}" for p in passages)
    return f"PASSAGES:\n{ps}\n\nANSWER TO CHECK:\n{answer}"
