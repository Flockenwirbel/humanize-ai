"""Activation route, test 2 (2026-12-07): steering instead of a reward. While v3 writes, add alpha * v to the residual
stream after layer L at every position, v = mean over same-content train pairs of h(human) - h(ai) at layer L (raw
mean-pooled states, H.npy of check texts). alpha = 1 shifts a text's mean state by the average human-minus-AI difference.
Nothing is optimised. Output in writer_gen.py format (arm ST{L}a{alpha}).
usage (box): venv2/bin/python steer_gen.py drafts40.json checks_in.json H.npy adapter out.json   (env L 18, ALPHAS "0,1,2,4", TEMP 0.7)
"""

import json
import os
import sys

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sft_train import PROMPT, REG  # noqa: E402

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
L = int(os.environ.get("L", 18))
ALPHAS = [float(a) for a in os.environ.get("ALPHAS", "0,1,2,4").split(",")]
LAYERS = (6, 12, 18, 24, 30, 36)
drafts = json.load(open(sys.argv[1], encoding="utf-8"))
rows = json.load(open(sys.argv[2], encoding="utf-8"))
H = np.load(sys.argv[3], mmap_mode="r")
pairs = {}
for r in rows:
    if r["group"] == "pair" and r["split"] == "train":
        pairs.setdefault(r["pair"], {})[r["side"]] = r["id"]
hi = np.array([v["human"] for v in pairs.values() if len(v) == 2])
ai = np.array([v["ai"] for v in pairs.values() if len(v) == 2])
li = LAYERS.index(L)
v = torch.tensor(
    (np.asarray(H[hi, li], np.float32) - np.asarray(H[ai, li], np.float32)).mean(0), dtype=torch.bfloat16, device="cuda"
)
print(
    "layer",
    L,
    "|v|",
    float(v.float().norm()),
    "mean |h|",
    float(np.linalg.norm(np.asarray(H[hi, li], np.float32), axis=1).mean()),
    flush=True,
)

tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda()
model = PeftModel.from_pretrained(base, sys.argv[4]).eval()
layers = model.base_model.model.model.layers
alpha = [0.0]


def hook(mod, inp, out):
    if alpha[0] == 0:
        return out
    if isinstance(out, tuple):
        return (out[0] + alpha[0] * v,) + tuple(out[1:])
    return out + alpha[0] * v


layers[L - 1].register_forward_hook(hook)  # output of layer index L-1 = hidden_states[L]
res = []
prompts = [
    tok.apply_chat_template(
        [{"role": "user", "content": PROMPT.format(reg=REG[d["register"]], text=d["text"])}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    for d in drafts
]
for a in ALPHAS:
    alpha[0] = a
    for k in range(0, len(drafts), 8):
        enc = tok(prompts[k : k + 8], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=int(os.environ.get("MAXTOK", 2600)),
                do_sample=True,
                temperature=float(os.environ.get("TEMP", 0.7)),
                top_p=0.95,
            )
        for j, d in enumerate(drafts[k : k + 8]):
            g = out[j, enc["input_ids"].shape[1] :]
            stop = bool((g == tok.eos_token_id).any() or (g == tok.convert_tokens_to_ids("<|im_end|>")).any())
            res.append(
                {
                    "arm": f"ST{L}a{a:g}",
                    "sample": 0,
                    "source_id": d["source_id"],
                    "register": d["register"],
                    "text": tok.decode(g, skip_special_tokens=True).strip(),
                    "finish": "stop" if stop else "length",
                }
            )
        print("alpha", a, "batch", k, flush=True)
    json.dump(res, open(sys.argv[5], "w", encoding="utf-8"), ensure_ascii=False)
print("generated", len(res))
