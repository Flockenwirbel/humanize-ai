"""Generate rewrites with the direct writer (Qwen3-4B, optional LoRA) via vLLM.

input: JSON list of {"source_id", "register", "text"} (the text to rewrite); output: JSON list with "arm", "sample", "text".
usage (box, PYTHONPATH=/root/work/hz): python -m humanize.writer.gen in.json out.json ARM [adapter_dir]
env: MODEL, N (samples per input, 1), TEMP (0.7), MAXTOK (3072), REP (repetition_penalty 1.0), FREQ (frequency_penalty 0),
     PROMPT_FILE, THINK, EAGER, NOCOPY, NOCOPY_PEN, BIAS, ALPHA, NEG. Genres: humanize/prompts.py REG (incl. news, fiction).
"""

import json
import os
import sys

NOCOPY = int(
    os.environ.get("NOCOPY", 0)
)  # >0: ban any token that completes a NOCOPY-token n-gram of the prompt (draft)
NOCOPY_PEN = float(os.environ.get("NOCOPY_PEN", 0))  # >0: subtract this from the banned logits instead of -inf
BIAS = os.environ.get("BIAS")  # path to a .npy logit bias (token_bias.py), scaled by ALPHA
if NOCOPY or BIAS:
    os.environ["VLLM_USE_V1"] = "0"  # logits processors need the V0 engine in vLLM 0.8.5
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.lora.request import LoRARequest  # noqa: E402

from ..config import MODEL  # noqa: E402
from ..prompts import PROMPT, REG  # noqa: E402

rows = json.load(open(sys.argv[1], encoding="utf-8"))
fout, arm = sys.argv[2], sys.argv[3]
adapter = sys.argv[4] if len(sys.argv) > 4 else None
llm = LLM(
    MODEL,
    dtype="bfloat16",
    max_model_len=8192,
    gpu_memory_utilization=0.85,
    enable_lora=bool(adapter),
    max_lora_rank=64,
    enforce_eager=os.environ.get("EAGER") == "1",
)  # EAGER=1 skips CUDA-graph capture (hung on 2026-12-07)
tok = llm.get_tokenizer()
TEMPLATE = (
    open(os.environ["PROMPT_FILE"], encoding="utf-8").read() if os.environ.get("PROMPT_FILE") else PROMPT
)  # fields: reg, text, topic, purpose, points
prompts = [
    tok.apply_chat_template(
        [
            {
                "role": "user",
                "content": TEMPLATE.format(
                    reg=REG[r["register"]],
                    text=r["text"],
                    topic=r.get("topic", ""),
                    purpose=r.get("purpose", ""),
                    points=r.get("points", ""),
                ),
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=os.environ.get("THINK") == "1",
    )
    for r in rows
]  # THINK=1 (2026-12-15 user: test thinking on)
sp = SamplingParams(
    n=int(os.environ.get("N", 1)),
    temperature=float(os.environ.get("TEMP", 0.7)),
    top_p=0.95,
    max_tokens=int(os.environ.get("MAXTOK", 3072)),
    repetition_penalty=float(os.environ.get("REP", 1.0)),
    frequency_penalty=float(os.environ.get("FREQ", 0.0)),
)
if NOCOPY:
    _cache = {}

    def nocopy(prompt_ids, out_ids, logits):
        key = (len(prompt_ids), hash(tuple(prompt_ids)))
        if key not in _cache:
            m = {}
            for i in range(len(prompt_ids) - NOCOPY + 1):
                m.setdefault(tuple(prompt_ids[i : i + NOCOPY - 1]), set()).add(prompt_ids[i + NOCOPY - 1])
            _cache[key] = m
        if len(out_ids) >= NOCOPY - 1:
            ban = _cache[key].get(tuple(out_ids[len(out_ids) - NOCOPY + 1 :]))
            if ban:
                if (
                    NOCOPY_PEN
                ):  # soft ban: names the model is near-sure of still pass; lazy copies with alternatives do not
                    logits[list(ban)] -= NOCOPY_PEN
                else:
                    logits[list(ban)] = -float("inf")
        return logits

    sp.logits_processors = [nocopy]
if BIAS:
    import numpy as np
    import torch

    _b = {}

    def human_bias(out_ids, logits):
        if "t" not in _b:
            v = np.load(BIAS) * float(os.environ.get("ALPHA", 1.0))
            if os.environ.get("NEG") == "1":  # only push down DeepSeek-typical tokens; no pull toward "human" tokens
                v = np.minimum(v, 0)
            t = torch.zeros(logits.shape[-1], dtype=logits.dtype, device=logits.device)
            n = min(len(v), logits.shape[-1])
            t[:n] = torch.tensor(v[:n], dtype=logits.dtype, device=logits.device)
            _b["t"] = t
        return logits + _b["t"]

    sp.logits_processors = (sp.logits_processors or []) + [human_bias]
outs = llm.generate(prompts, sp, lora_request=LoRARequest("w", 1, adapter) if adapter else None)
res = []
for r, o in zip(rows, outs):
    for k, c in enumerate(o.outputs):
        t, think = c.text.strip(), ""
        if "</think>" in t:  # thinking mode: keep the reasoning apart, the rewrite is what follows </think>
            think, t = t.split("</think>", 1)
            think, t = think.replace("<think>", "").strip(), t.strip()
        res.append(
            {
                "arm": arm,
                "sample": k,
                "source_id": r["source_id"],
                "register": r["register"],
                "text": t,
                "finish": c.finish_reason,
                **({"think": think} if think else {}),
            }
        )
json.dump(res, open(fout, "w", encoding="utf-8"), ensure_ascii=False)
print("generated", len(res))
