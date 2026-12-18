"""Sharpening check (2026-12-14, findings §24): did the RL adapter make the writer more certain of its own wording?
For each test text (pairs [{id, register, orig, new}]), under the SFT model (adapter disabled) and under the RL adapter:
mean token log-prob of the text and mean next-token entropy over the text positions.
usage (box): python grpo_sharp.py rl_adapter out.jsonl name1=pairs1.json [name2=pairs2.json ...]   env: MODEL, BASE_ADAPTER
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

MODEL = os.environ["MODEL"]
tok = AutoTokenizer.from_pretrained(MODEL)


def enc(reg, inp, target):  # identical to grpo_train.enc
    msgs = [{"role": "user", "content": PROMPT.format(reg=REG[reg], text=inp)}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    ti = tok(target + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return pi + ti, len(pi)


def stats(model, ids, np_):
    x = torch.tensor([ids], device="cuda")
    h = model.base_model.model.model(input_ids=x, use_cache=False).last_hidden_state[0, np_ - 1 : -1]
    lg = model.base_model.model.lm_head(h).float()
    lp = F.log_softmax(lg, -1)
    tok_lp = lp.gather(1, x[0, np_:, None])[:, 0]
    ent = -(lp.exp() * lp).sum(-1)
    return tok_lp.mean().item(), ent.mean().item()


model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
if os.environ.get("BASE_ADAPTER"):
    model = PeftModel.from_pretrained(model, os.environ["BASE_ADAPTER"]).merge_and_unload()
model = PeftModel.from_pretrained(model.cuda(), sys.argv[1]).eval()
with open(sys.argv[2], "w") as f, torch.no_grad():
    for arg in sys.argv[3:]:
        name, path = arg.split("=", 1)
        for p in json.load(open(path, encoding="utf-8")):
            ids, np_ = enc(p["register"], p["orig"], p["new"])
            with model.disable_adapter():
                s_lp, s_ent = stats(model, ids, np_)
            r_lp, r_ent = stats(model, ids, np_)
            f.write(
                json.dumps(
                    {"set": name, "id": p["id"], "sft_lp": s_lp, "sft_ent": s_ent, "rl_lp": r_lp, "rl_ent": r_ent}
                )
                + "\n"
            )
