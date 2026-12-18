"""Score texts for DeepSeek writing habits with Qwen3-4B + a trained SAE (scripts/sae.py), plus probe score and perplexity.

habits.json: {"layer": 18, "sae": "sae18b/sae.pt", "features": {"<id>": "name", ...}}
input: JSON list of {"key": ..., "text": ...}; output: JSON list with, per text,
  habit       mean over tokens of the summed activation of the habit features (per-token, so length does not help)
  mass        the same over every DeepSeek-skewed feature ("mass_features" in habits.json)
  probe24     human-vs-DeepSeek probe score at layer 24 (from probes.npz; > 0 = human-ward), a check the habits were not built on
  ppl         Qwen perplexity of the text (fluency check)
  sentences   [text, start, end, habit sum, {feature name: activation}] per sentence
usage: venv/bin/python habit_score.py habits.json probes.npz in.json out.json
"""

import json
import math
import re
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/root/shared-nvme/humanize/models/Qwen3-4B"
cfg, probes, inp, outp = sys.argv[1:5]
H = json.load(open(cfg, encoding="utf-8"))
L = H["layer"]
feats = {int(k): v for k, v in H["features"].items()}
fid = torch.tensor(sorted(feats), device="cuda")
mid = torch.tensor(
    sorted(H.get("mass_features", [])) or [0], device="cuda"
)  # every DeepSeek-skewed feature: catches swapped-in habits
ck = torch.load(H["sae"])
st = ck["state"]
W_enc, b_enc, b_dec = st["W_enc"].cuda(), st["b_enc"].cuda(), st["b_dec"].cuda()
mu, s, K = ck["mu"].cuda(), ck["s"].cuda(), ck["k"]
P = np.load(probes)
w24, b24 = torch.tensor(P["w24"], device="cuda", dtype=torch.float32), float(P["b24"])
tok = AutoTokenizer.from_pretrained(MODEL)
lm = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
rows = json.load(open(inp, encoding="utf-8"))
SENT = re.compile(r"[^。！？!?]+[。！？!?”」』）)]*")
out = []
with torch.no_grad():
    for r in rows:
        t = r["text"]
        enc = tok(t, return_tensors="pt", truncation=True, max_length=2048, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")[0][1:].tolist()
        enc = {k: v.cuda() for k, v in enc.items()}
        o = lm(**enc, output_hidden_states=True)
        nll = torch.nn.functional.cross_entropy(o.logits[0, :-1].float(), enc["input_ids"][0, 1:])
        h = o.hidden_states[L][0, 1:].float()
        pre = torch.relu(((h - mu) / s - b_dec) @ W_enc + b_enc)
        v, ix = pre.topk(K, dim=-1)
        full = torch.zeros_like(pre).scatter_(1, ix, v)
        mass = float(full[:, mid].sum(1).mean())
        act = full[:, fid]  # [T, n_habits]
        per_tok = act.sum(1).cpu().numpy()
        actn = act.cpu().numpy()
        p24 = float((o.hidden_states[24][0, 1:].float() @ w24).mean() + b24)
        sents = []
        for m in SENT.finditer(t):
            sel = [i for i, (a, _) in enumerate(offs) if m.start() <= a < m.end()]
            if not sel:
                continue
            by = {
                feats[int(f)]: round(float(actn[sel, j].sum()), 2)
                for j, f in enumerate(fid.tolist())
                if actn[sel, j].sum() > 0
            }
            sents.append([m.group(), m.start(), m.end(), round(float(per_tok[sel].sum()), 2), by])
        out.append(
            {
                "key": r["key"],
                "habit": round(float(per_tok.mean()), 4),
                "mass": round(mass, 4),
                "probe24": round(p24, 3),
                "ppl": round(math.exp(float(nll)), 3),
                "tokens": len(per_tok),
                "sentences": sents,
            }
        )
json.dump(out, open(outp, "w", encoding="utf-8"), ensure_ascii=False)
print(f"scored {len(out)}", flush=True)
