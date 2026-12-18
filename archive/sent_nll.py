"""Filter condition "not broken" (2026-12-07): Qwen3-4B base surprise per sentence, in the context of the whole text.
For each text: split into sentences (。！？… and line breaks), mean token NLL of each sentence given everything before it.
usage (box): venv/bin/python sent_nll.py in.json out.json   in = list of {"key", "text"}; out = {key: [[sentence, nll, ntok], ...]}
"""

import json
import os
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
SENT = re.compile(r"[^。！？…\n]+[。！？…]*[”」』）]?")
rows = json.load(open(sys.argv[1], encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "right"
lm = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
out = {}
order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
with torch.no_grad():
    for k0 in range(0, len(order), 8):
        b = [rows[i] for i in order[k0 : k0 + 8]]
        enc = tok(
            [r["text"] for r in b],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=16384,
            return_offsets_mapping=True,
        )
        offs = enc.pop("offset_mapping")
        enc = {k: v.cuda() for k, v in enc.items()}
        hid = lm.model(**enc).last_hidden_state  # lm head per text: full-batch fp32 logits of long texts do not fit
        for j, r in enumerate(b):
            m = enc["attention_mask"][j, 1:].bool()
            n = int(enc["attention_mask"][j].sum())
            ce = torch.nn.functional.cross_entropy(
                lm.lm_head(hid[j, : n - 1]).float(), enc["input_ids"][j, 1:n], reduction="none"
            )
            nll = torch.cat([ce, ce.new_zeros(m.numel() - ce.numel())]).cpu().numpy()
            st = offs[j, 1:, 0].numpy()
            ok = m.cpu().numpy()
            res = []
            for s in SENT.finditer(r["text"]):
                sel = ok & (st >= s.start()) & (st < s.end())
                if sel.sum() >= 3 and s.group().strip():
                    res.append([s.group().strip(), float(nll[sel].mean()), int(sel.sum())])
            out[r["key"]] = res
        if k0 % 400 == 0:
            print(k0, "of", len(rows), flush=True)
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False)
print("done", len(out), flush=True)
