"""GRPO diagnostic (2026-12-14, user: investigate why GRPO fails). For each training row, the per-token log-prob of the
response under the reference (SFT, adapter disabled) and under the trained RL adapter -> did the update move toward the
rewarded samples? Writes one line per row: {id, adv, r, n, dsum, dmean}.
usage (box): venv2/bin/python grpo_diag.py rows.jsonl rl_adapter out.jsonl     env: MODEL, BASE_ADAPTER, MAXLEN (5200)
"""

import json
import os
import sys

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sft_train import PROMPT, REG  # noqa: E402

MODEL, MAXLEN = os.environ["MODEL"], int(os.environ.get("MAXLEN", 5200))
tok = AutoTokenizer.from_pretrained(MODEL)


def enc(reg, inp, target):  # identical to grpo_train.enc
    msgs = [{"role": "user", "content": PROMPT.format(reg=REG[reg], text=inp)}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    ti = tok(target + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return (pi + ti)[:MAXLEN], len(pi)


def tok_logp(model, ids, np_):  # identical to grpo_train.tok_logp
    x = torch.tensor([ids], device="cuda")
    h = model.base_model.model.model(input_ids=x, use_cache=False).last_hidden_state[0, np_ - 1 : -1]
    lg = model.base_model.model.lm_head(h).float()
    return -F.cross_entropy(lg, x[0, np_:], reduction="none")


rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
if os.environ.get("BASE_ADAPTER"):
    model = PeftModel.from_pretrained(model, os.environ["BASE_ADAPTER"]).merge_and_unload()
model = PeftModel.from_pretrained(model.cuda(), sys.argv[2]).eval()
with open(sys.argv[3], "w") as f, torch.no_grad():
    for r in rows:
        ids, np_ = enc(r["register"], r["input"], r["text"])
        with model.disable_adapter():
            ref = tok_logp(model, ids, np_)
        pol = tok_logp(model, ids, np_)
        d = pol - ref
        f.write(
            json.dumps(
                {
                    "id": r["id"],
                    "adv": r["adv"],
                    "r": r["r"],
                    "n": len(d),
                    "dsum": d.sum().item(),
                    "dmean": d.mean().item(),
                }
            )
            + "\n"
        )
