"""Inside-the-model probes at student error onsets (2026-12-13; user: reveal the mechanism inside the model).
Data: student sample (rejected) + Sol minimal fix; hunks = difflib 'replace' ops on generated token ids with a fresh (not draft-copied) onset.
At the onset position (prefix = the student's own text):
  1. logit lens: per layer, logit(err) - logit(fix) and the rank of each, via final norm + lm_head on the residual stream
  2. LoRA layer-group ablation: logp(err) - logp(fix) with the adapter switched off in one group of layers at a time
  3. attention (eager, mean over heads): mass on the draft (prompt) per layer; whether the most-attended draft token (layers 18-35)
     is the error token / the fix token
Controls: fresh tokens >= 6 away from any hunk: same quantities with err = sampled token, fix = the model's 2nd choice.
usage (box): python probe_inside.py fixes.jsonl pairs.json out.json   env ADAPTER, LIMIT, NCTRL (5)"""

import difflib
import json
import os
import random
import re
import sys

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sft_train import PROMPT, REG  # noqa: E402

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
NCTRL = int(os.environ.get("NCTRL", 5))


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


fixes = {}
for l in open(sys.argv[1], encoding="utf-8"):
    x = json.loads(l)
    if x.get("applied", 1):
        fixes[x["id"]] = x
rows = {r["id"]: r for r in json.load(open(sys.argv[2], encoding="utf-8"))}
items = [(rows[i], f) for i, f in fixes.items() if i in rows][: int(os.environ.get("LIMIT", 10**6))]
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager"
)
model = PeftModel.from_pretrained(model, os.environ["ADAPTER"])
model.eval()
core = model.base_model.model  # Qwen3ForCausalLM
layers = core.model.layers
NL = len(layers)
lora = []
for name, m in model.named_modules():
    if hasattr(m, "scaling") and isinstance(m.scaling, dict) and "default" in m.scaling:
        li = int(re.search(r"layers\.(\d+)\.", name).group(1))
        lora.append((li, m, m.scaling["default"]))
GROUPS = [(0, 9), (9, 18), (18, 27), (27, NL)]

QPOS = []  # absolute query positions whose attention rows we keep
ATT = {}


def att_hook(li):
    def h(mod, inp, out):
        w = out[1]
        if w is not None and QPOS:
            ATT[li] = w[0, :, QPOS, :].float().mean(0).cpu()  # [n_q, L] mean over heads
        return (out[0], None) + tuple(out[2:])

    return h


for li, layer in enumerate(layers):
    layer.self_attn.register_forward_hook(att_hook(li))


def set_lora(off_range=None):
    for li, m, s in lora:
        m.scaling["default"] = 0.0 if off_range and off_range[0] <= li < off_range[1] else s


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
    d_ids = tok(r["orig"], add_special_tokens=False)["input_ids"]
    mark = copy_marks(d_ids, ge)
    ops = [o for o in difflib.SequenceMatcher(None, ge, gf, autojunk=False).get_opcodes() if o[0] != "equal"]
    near = set()
    for _, i1, i2, _, _ in ops:
        near.update(range(i1 - 6, i2 + 6))
    hunks = [
        (i1, ge[i1], gf[j1]) for tag, i1, i2, j1, j2 in ops if tag == "replace" and not mark[i1] and ge[i1] != gf[j1]
    ]
    ctrl_pos = [t for t in range(1, len(ge)) if not mark[t] and t not in near]
    ctrl_pos = random.sample(ctrl_pos, min(NCTRL, len(ctrl_pos)))
    if not hunks:
        continue
    x = torch.tensor([pi + ge], device="cuda")
    P = len(pi)
    # draft span inside the prompt: locate the draft token ids in the prompt
    ds = next((k for k in range(P - len(d_ids) + 1) if pi[k : k + len(d_ids)] == d_ids), None)
    if ds is None:  # tokenization at the boundary may differ; approximate: draft = last part of the user turn
        ds = max(0, P - len(d_ids) - 6)
    de = ds + len(d_ids)
    pos_all = [P + i - 1 for i, _, _ in hunks] + [P + t - 1 for t in ctrl_pos]
    QPOS[:] = pos_all
    ATT.clear()
    with torch.no_grad():
        set_lora(None)
        o = model(input_ids=x, output_hidden_states=True, output_attentions=True)
        hs = o.hidden_states  # NL+1
        final_lp = F.log_softmax(o.logits[0, pos_all].float(), -1)
        lens = []
        for k, p in enumerate(pos_all):
            if k < len(hunks):
                a, b = hunks[k][1], hunks[k][2]
            else:
                t = ctrl_pos[k - len(hunks)]
                a = ge[t]
                top2 = final_lp[k].topk(2).indices.tolist()
                b = top2[1] if top2[0] == a else top2[0]
            row = []
            for li in range(1, NL + 1):
                h = hs[li][0, p]
                lg = core.lm_head(
                    h if li == NL else core.model.norm(h)
                ).float()  # HF's last hidden state is already normed
                row.append([round((lg[a] - lg[b]).item(), 3), int((lg > lg[a]).sum()), int((lg > lg[b]).sum())])
            lens.append((a, b, row, round((final_lp[k, a] - final_lp[k, b]).item(), 3)))
        att = []
        for k, p in enumerate(pos_all):
            a, b = lens[k][0], lens[k][1]
            mass = [round(ATT[li][k, ds:de].sum().item(), 4) for li in range(NL)]
            late = torch.stack([ATT[li][k, ds:de] for li in range(18, NL)]).mean(0)
            top = late.topk(min(5, de - ds)).indices.tolist()
            top_ids = [d_ids[t] for t in top]
            att.append(
                {
                    "draft_mass": mass,
                    "top1_is_err": top_ids[0] == a,
                    "top5_has_err": a in top_ids,
                    "top1_is_fix": top_ids[0] == b,
                    "top5_has_fix": b in top_ids,
                    "err_in_draft": a in d_ids,
                    "fix_in_draft": b in d_ids,
                }
            )
        abl = []
        for g in GROUPS:
            set_lora(g)
            lp = F.log_softmax(model(input_ids=x).logits[0, pos_all].float(), -1)
            abl.append([round((lp[k, lens[k][0]] - lp[k, lens[k][1]]).item(), 3) for k in range(len(pos_all))])
        set_lora(None)
        with model.disable_adapter():
            lp = F.log_softmax(model(input_ids=x).logits[0, pos_all].float(), -1)
            base = [round((lp[k, lens[k][0]] - lp[k, lens[k][1]]).item(), 3) for k in range(len(pos_all))]
    QPOS[:] = []
    recs = []
    for k in range(len(pos_all)):
        recs.append(
            {
                "kind": "err" if k < len(hunks) else "ctrl",
                "a": tok.decode([lens[k][0]]),
                "b": tok.decode([lens[k][1]]),
                "final": lens[k][3],
                "lens": lens[k][2],
                "att": att[k],
                "abl": [abl[g][k] for g in range(len(GROUPS))],
                "base": base[k],
            }
        )
    out.append({"id": r["id"], "recs": recs})
    del o, hs
    torch.cuda.empty_cache()
    if n % 20 == 0:
        print(n, len(items), flush=True)
json.dump(out, open(sys.argv[3], "w"), ensure_ascii=False)
print("done", len(out))
