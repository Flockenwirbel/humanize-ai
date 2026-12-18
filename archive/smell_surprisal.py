"""Per aligned group (from smell_locate.py output): Qwen3-4B surprisal (mean NLL per char, in the context of its own full text)
of the human version and the DeepSeek version, to test whether the smell carried by a group is predictability.
usage (box): venv/bin/python smell_surprisal.py locate_out.json out.json   (env MODEL)
"""

import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
tok = AutoTokenizer.from_pretrained(MODEL)
lm = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
R = json.load(open(sys.argv[1], encoding="utf-8"))


@torch.no_grad()
def char_nll(text):
    """NLL of each token, assigned to the char where the token starts"""
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
    off = enc.pop("offset_mapping")[0]
    ids = enc["input_ids"].cuda()
    logp = torch.log_softmax(lm(ids).logits[0, :-1].float(), -1)
    nll = -logp.gather(1, ids[0, 1:, None])[:, 0].cpu()
    return [(int(off[i + 1, 0]), int(off[i + 1, 1]), float(nll[i])) for i in range(len(nll))]


out = []
for r in R:
    th = "".join(g["human"] for g in r["groups"])
    ta = "".join(g["ai"] for g in r["groups"])
    nh, na = char_nll(th), char_nll(ta)
    ph = pa = 0
    for g in r["groups"]:
        lo_h, hi_h = ph, ph + len(g["human"])
        lo_a, hi_a = pa, pa + len(g["ai"])
        ph, pa = hi_h, hi_a
        sh = sum(x[2] for x in nh if lo_h <= x[0] < hi_h)
        sa = sum(x[2] for x in na if lo_a <= x[0] < hi_a)
        out.append(
            {
                "sid": r["source_id"],
                "k": g["k"],
                "inject": g["inject"],
                "sim": g["sim"],
                "len_h": len(g["human"]),
                "len_a": len(g["ai"]),
                "nll_h": sh,
                "nll_a": sa,
            }
        )
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"))
print("groups", len(out))
