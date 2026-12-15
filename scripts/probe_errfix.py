"""Probe A (2026-12-13, mechanism of student errors): teacher-forced scoring of the student's own erroneous sample vs Sol's minimal fix.
For each token-level hunk (difflib on generated token ids, rejected vs fixed), at the onset position under the REJECTED prefix:
  logp/rank of the sampled error token, logp/rank of the fix's first token, entropy; span logp (hunk + 20 tokens) in both sequences.
Controls: generated tokens of the rejected text that are fresh (not in a >=3-token draft-copied run) and >= 6 tokens from any hunk.
Models: student (LoRA on), base (adapter disabled), half (LoRA scaling x0.5).
usage (box): python probe_errfix.py fixes.jsonl drafts.json out.json   (fixes: {id, fixed}, id 'fx|source_id|sample'; drafts: pairs.json rows {id, register, orig, new})
env: MODEL (Qwen3-4B), ADAPTER, LIMIT"""

import difflib
import json
import os
import random
import sys

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sft_train import PROMPT, REG  # noqa: E402

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
fixes = {}
for l in open(sys.argv[1], encoding="utf-8"):
    x = json.loads(l)
    if x.get("applied", 1):
        fixes[x["id"]] = x
rows = {r["id"]: r for r in json.load(open(sys.argv[2], encoding="utf-8"))}
items = [(rows[i], f) for i, f in fixes.items() if i in rows][: int(os.environ.get("LIMIT", 10**6))]
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
model = PeftModel.from_pretrained(model, os.environ["ADAPTER"])
model.eval()
lora_mods = [
    m for m in model.modules() if hasattr(m, "scaling") and isinstance(m.scaling, dict) and "default" in m.scaling
]
base_scale = {id(m): m.scaling["default"] for m in lora_mods}


def set_scale(s):
    for m in lora_mods:
        m.scaling["default"] = base_scale[id(m)] * s


def copy_marks(d, g):
    grams = set()
    for n in range(1, 41):
        for i in range(len(d) - n + 1):
            grams.add(tuple(d[i : i + n]))
    mark = [0] * len(g)
    j = 0
    while j < len(g):
        k = 0
        while j + k < len(g) and k < 40 and tuple(g[j : j + k + 1]) in grams:
            k += 1
        if k >= 3:
            for t in range(j, j + k):
                mark[t] = 1
        j += max(k, 1)
    return mark


@torch.no_grad()
def score(prompt_ids, gen_ids):
    """per generated token: logp, rank, entropy; plus full log-dist at each position (kept on GPU, returned as tensor)"""
    x = torch.tensor([prompt_ids + gen_ids], device="cuda")
    logits = model(input_ids=x).logits[0, len(prompt_ids) - 1 : -1].float()
    lp = F.log_softmax(logits, -1)
    g = torch.tensor(gen_ids, device="cuda")
    tlp = lp.gather(1, g[:, None])[:, 0]
    rank = (lp > tlp[:, None]).sum(1)
    ent = -(lp.exp() * lp).sum(1)
    return lp, tlp.cpu().tolist(), rank.cpu().tolist(), ent.cpu().tolist()


random.seed(0)
out = []
for n, (r, f) in enumerate(items):
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": PROMPT.format(reg=REG[r["register"]], text=r["orig"])}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    pi = tok(prompt, add_special_tokens=False)["input_ids"]
    ge = tok(r["new"], add_special_tokens=False)["input_ids"]
    gf = tok(f["fixed"], add_special_tokens=False)["input_ids"]
    mark = copy_marks(tok(r["orig"], add_special_tokens=False)["input_ids"], ge)
    ops = [o for o in difflib.SequenceMatcher(None, ge, gf, autojunk=False).get_opcodes() if o[0] != "equal"]
    near = set()
    for _, i1, i2, _, _ in ops:
        near.update(range(i1 - 6, i2 + 6))
    ctrl = [t for t in range(len(ge)) if not mark[t] and t not in near]
    ctrl = random.sample(ctrl, min(15, len(ctrl)))
    rec = {"id": r["id"], "register": r["register"], "n_gen": len(ge), "hunks": [], "ctrl": {}}
    per = {}
    for name, s in (("student", 1.0), ("half", 0.5), ("base", 0.0)):
        if s == 0.0:
            with model.disable_adapter():
                lpe, te, re_, ee = score(pi, ge)
                _, tf, _, _ = score(pi, gf)
        else:
            set_scale(s)
            lpe, te, re_, ee = score(pi, ge)
            _, tf, _, _ = score(pi, gf)
        hs = []
        for tag, i1, i2, j1, j2 in ops:
            on = min(i1, len(ge) - 1)
            fix_tok = gf[j1] if j1 < len(gf) else None
            fl = lpe[on, fix_tok].item() if fix_tok is not None else None
            frank = int((lpe[on] > lpe[on, fix_tok]).sum().item()) if fix_tok is not None else None
            span_e = sum(te[i1 : min(len(te), i2 + 20)])
            span_f = sum(tf[j1 : min(len(tf), j2 + 20)])
            hs.append(
                {
                    "tag": tag,
                    "i1": i1,
                    "i2": i2,
                    "j1": j1,
                    "j2": j2,
                    "copied_onset": mark[on],
                    "lp_err": te[on] if i2 > i1 else None,
                    "rank_err": re_[on] if i2 > i1 else None,
                    "lp_fix": fl,
                    "rank_fix": frank,
                    "ent": ee[on],
                    "span_err": span_e,
                    "span_fix": span_f,
                    "err_txt": tok.decode(ge[i1:i2]),
                    "fix_txt": tok.decode(gf[j1:j2]),
                    "ctx": tok.decode(ge[max(0, i1 - 12) : i1]),
                }
            )
        per[name] = hs
        rec["ctrl"][name] = [{"lp": te[t], "rank": re_[t], "ent": ee[t]} for t in ctrl]
        del lpe
    set_scale(1.0)
    for k in range(len(ops)):
        rec["hunks"].append({m: per[m][k] for m in per})
    out.append(rec)
    if n % 20 == 0:
        print(n, len(items), flush=True)
json.dump(out, open(sys.argv[3], "w"), ensure_ascii=False)
print("done", len(out))
