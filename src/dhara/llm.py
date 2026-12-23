"""Local instruction LLM with batched generation (Hugging Face transformers).

* 2 x T4 (about 30 GB): fp16 weights split across both GPUs.
* one 16 GB GPU: 4-bit NF4 (bitsandbytes).
After loading we run a sanity check, because fp16 on T4 can overflow for some
models; if the output looks broken we fall back to the next candidate model.
"""
from __future__ import annotations

import re
import time

from .retrieval import free_gpu

_THINK = re.compile(r"<think>.*?</think>", re.S)


def _fp16_fits(model_name: str, mem: list[float]) -> bool:
    """fp16 weights (2 bytes/param) + ~25% KV/activation headroom must fit in the usable memory."""
    m = re.search(r"(\d+(?:\.\d+)?)B", model_name)
    params_b = float(m.group(1)) if m else 8.0
    return params_b * 2 * 1.25 + 2 <= sum(mem) - 2.5 * len(mem)


def gpu_memory_gb() -> list[float]:
    import torch

    if not torch.cuda.is_available():
        return []
    return [torch.cuda.get_device_properties(i).total_memory / 1e9 for i in range(torch.cuda.device_count())]


class LLM:
    def __init__(self, model_name: str, batch_prompt_tokens: int = 24000):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        mem = gpu_memory_gb()
        kw: dict = {}
        if not mem:
            self.mode = "cpu-fp32"
            kw["dtype"] = torch.float32
        elif _fp16_fits(model_name, mem):
            self.mode = f"fp16 x{len(mem)} GPU"
            kw.update(dtype=torch.float16, device_map="auto",
                      max_memory={i: f"{max(m - 2.5, 1):.0f}GiB" for i, m in enumerate(mem)})
        else:
            from transformers import BitsAndBytesConfig

            self.mode = "4bit-nf4"
            kw.update(device_map="auto", quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16))
        t0 = time.time()
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
        except TypeError:  # transformers < 4.56 uses torch_dtype
            if "dtype" in kw:
                kw["torch_dtype"] = kw.pop("dtype")
            self.model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
        self.model.eval()
        self.load_seconds = round(time.time() - t0, 1)
        self.batch_prompt_tokens = batch_prompt_tokens if mem else 4000
        self.device = next(self.model.parameters()).device

    # ------------------------------------------------------------------ prompts
    def format(self, system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # --------------------------------------------------------------- generation
    def generate(self, prompts: list[tuple[str, str]], max_new_tokens: int = 320, temperature: float = 0.0,
                 desc: str = "generate", seed: int = 0) -> tuple[list[str], list[float]]:
        """prompts: list of (system, user). Returns (outputs, per-item amortised seconds)."""
        import torch

        texts = [self.format(s, u) for s, u in prompts]
        lens = [len(self.tok(t, add_special_tokens=False).input_ids) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: -lens[i])  # long first: OOM shows up early
        outputs: list[str] = [""] * len(texts)
        secs: list[float] = [0.0] * len(texts)
        i, done, t_start = 0, 0, time.time()
        budget = self.batch_prompt_tokens
        while i < len(order):
            # Fill a batch up to the token budget (padding to the longest member).
            bs = 1
            while i + bs < len(order) and lens[order[i]] * (bs + 1) <= budget and bs < 32:
                bs += 1
            idx = order[i: i + bs]
            try:
                t0 = time.time()
                enc = self.tok([texts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
                gen_kw = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id, repetition_penalty=1.05)
                if temperature > 0:
                    torch.manual_seed(seed + i)
                    gen_kw.update(do_sample=True, temperature=temperature, top_p=0.9)
                else:
                    gen_kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
                with torch.inference_mode():
                    out = self.model.generate(**enc, **gen_kw)
                new = out[:, enc["input_ids"].shape[1]:]
                dec = self.tok.batch_decode(new, skip_special_tokens=True)
                dt = (time.time() - t0) / len(idx)
                for j, d in zip(idx, dec):
                    outputs[j] = _THINK.sub("", d).strip()
                    secs[j] = dt
                i += bs
                done += bs
                if done % 32 < bs or i >= len(order):
                    rate = done / max(time.time() - t_start, 1e-6)
                    print(f"  [{desc}] {done}/{len(order)}  ({rate:.2f} items/s, batch={bs})", flush=True)
            except torch.cuda.OutOfMemoryError:
                free_gpu()
                if bs == 1:
                    raise
                budget = max(lens[order[i]], budget // 2)
                print(f"  [{desc}] OOM -> token budget {budget}", flush=True)
        return outputs, secs

    def close(self) -> None:
        del self.model
        free_gpu()


def looks_sane(text: str) -> bool:
    t = text.strip()
    if len(t) < 2:
        return False
    if re.search(r"(.)\1{12,}", t):  # "!!!!!!!!!!!!" style overflow garbage
        return False
    return bool(re.search(r"[A-Za-z\u0980-\u09ff]", t))


def load_llm(candidates: list[str], batch_prompt_tokens: int, log) -> LLM:
    """Load the first candidate that passes an English + Bangla sanity check."""
    last_err = None
    for name in candidates:
        if name == "stub":
            log("Using StubLLM (local smoke test only)")
            return StubLLM()  # type: ignore[return-value]
        try:
            log(f"Loading LLM {name} ...")
            llm = LLM(name, batch_prompt_tokens)
            outs, _ = llm.generate([
                ("You are a helpful assistant.", "What is the capital of Bangladesh? Answer in one short sentence."),
                ("You are a helpful assistant.", "বাংলাদেশের রাজধানীর নাম কী? এক বাক্যে বাংলায় উত্তর দিন।"),
            ], max_new_tokens=40, desc="sanity")
            log(f"  sanity EN: {outs[0][:120]!r}")
            log(f"  sanity BN: {outs[1][:120]!r}")
            if all(looks_sane(o) for o in outs):
                log(f"  -> using {name} ({llm.mode}, loaded in {llm.load_seconds}s)")
                return llm
            log(f"  -> {name} produced broken output in {llm.mode}; trying next candidate")
            llm.close()
        except Exception as e:  # noqa: BLE001
            last_err = e
            log(f"  -> failed to load {name}: {type(e).__name__}: {str(e)[:300]}")
            free_gpu()
    raise RuntimeError(f"No LLM candidate could be loaded: {last_err}")


class StubLLM:
    """Deterministic fake LLM used ONLY by the local CPU smoke test (no model downloads).

    It reads the task out of the prompt and returns well-formed output, so every
    pipeline stage (parsing, filtering, metrics, charts, zip) runs end to end.
    """

    name, mode, load_seconds = "stub", "stub", 0.0

    def generate(self, prompts, max_new_tokens=320, temperature=0.0, desc="", seed=0):
        import json

        outs = []
        for system, user in prompts:
            if "TASK:QGEN" in system:
                body = user.split("PASSAGE", 1)[-1]
                words = re.findall(r"[A-Za-z\u0980-\u09ff]{4,}", body)[:6]
                lang_bn = "Write the question in Bangla" in user
                q = ("এই বিষয়ে আইনে কী বলা আছে: " if lang_bn else "What does the law say about ") + " ".join(words[:4]) + "?"
                outs.append(json.dumps({"question": q, "answer": " ".join(words)}, ensure_ascii=False))
            elif "TASK:VERIFY" in system:
                outs.append('{"answerable": true, "answer_supported": true, "self_contained": true, "needs_all_passages": true}')
            elif "TASK:UNANSWERABLE_CHECK" in system:
                outs.append('{"answerable_from_passages": false}')
            elif "TASK:JUDGE_CORRECT" in system:
                outs.append('{"verdict": "partially_correct", "reason": "stub"}')
            elif "TASK:JUDGE_FAITHFUL" in system:
                outs.append('{"verdict": "fully_supported", "unsupported_claims": []}')
            elif "TASK:RAG" in system:
                m = re.search(r"\[([^\]]+)\]", user.split("QUESTION")[0])
                outs.append(f"The passage covers this. [{m.group(1)}]" if m else "I can't find this in the documents.")
            else:
                outs.append("Dhaka is the capital. [Constitution Art. 5]")
        return outs, [0.001] * len(outs)

    def close(self):
        pass
