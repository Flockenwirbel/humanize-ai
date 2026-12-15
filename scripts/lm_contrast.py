"""Contrastive style LMs (2026-12-10, box): two LoRA adapters on Qwen3-4B trained as plain language models, one on human
texts, one on DeepSeek texts (export2 train split, eval40 sources excluded, same normalization). A text's score is
mean over tokens of [log p_human - log p_deepseek]: high when its choices are likely for a human writer and unlikely
for DeepSeek; churn or damage is unlikely under both and should not earn credit.
usage (box, venv2):
  python lm_contrast.py train texts.json out_dir            (texts: list of strings; env EPOCHS 1, LR 1e-4, RANK 16, MAXLEN 1024)
  python lm_contrast.py score adapter_h adapter_d sets.json out.json   (sets: {name: [{source_id, text}]}; also per-sentence for "pairs")
"""

import json
import os
import random
import re
import sys

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
MAXLEN = int(os.environ.get("MAXLEN", 1024))
tok = AutoTokenizer.from_pretrained(MODEL)


def sents(t):
    return [s for s in re.findall(r"[^。！？!?…]*[。！？!?…]+[”」』）)]*|[^。！？!?…]+$", t) if s.strip()]


if sys.argv[1] == "train":
    texts = json.load(open(sys.argv[2], encoding="utf-8"))
    out = sys.argv[3]
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(os.environ.get("RANK", 16)),
            lora_alpha=2 * int(os.environ.get("RANK", 16)),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
        ),
    )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(os.environ.get("LR", 1e-4)))
    model.train()
    step = 0
    for ep in range(int(os.environ.get("EPOCHS", 1))):
        random.Random(ep).shuffle(texts)
        for i, t in enumerate(texts):
            ids = tok(t, return_tensors="pt", truncation=True, max_length=MAXLEN)["input_ids"].cuda()
            loss = model(input_ids=ids, labels=ids).loss / 8
            loss.backward()
            if (i + 1) % 8 == 0:
                opt.step()
                opt.zero_grad()
                step += 1
                if step % 25 == 0:
                    print("ep", ep, "step", step, "loss", round(loss.item() * 8, 3), flush=True)
    model.save_pretrained(out)
    print("saved", out)
else:
    ah, ad, sets_p, outp = sys.argv[2:6]
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
    model = PeftModel.from_pretrained(base, ah, adapter_name="h")
    model.load_adapter(ad, adapter_name="d")
    S = json.load(open(sets_p, encoding="utf-8"))

    @torch.no_grad()
    def tok_lp(text):
        enc = tok(text, return_tensors="pt", truncation=True, max_length=2048, return_offsets_mapping=True)
        off = enc.pop("offset_mapping")[0][1:]
        ids = enc["input_ids"].cuda()
        r = {}
        for a in ("h", "d"):
            model.set_adapter(a)
            lp = torch.log_softmax(model(input_ids=ids).logits[0, :-1].float(), -1)
            r[a] = lp.gather(1, ids[0, 1:, None])[:, 0].cpu()
        return (r["h"] - r["d"]).numpy(), r["h"].numpy(), off.numpy()

    res = {}
    for name, rows in S.items():
        out = []
        for row in rows:
            diff, lph, off = tok_lp(row["text"])
            rec = {
                "source_id": row["source_id"],
                "contrast": float(diff.mean()),
                "nll_h": float(-lph.mean()),
                "n": len(diff),
            }
            if row.get("per_sentence"):
                ss, pos, per = sents(row["text"]), 0, []
                for s in ss:
                    sel = (off[:, 0] >= pos) & (off[:, 0] < pos + len(s))
                    per.append([s, float(diff[sel].sum()), int(sel.sum())])
                    pos += len(s)
                rec["sentences"] = per
            out.append(rec)
        res[name] = out
        print(
            f"{name:14} n {len(out):3}  contrast {sum(r['contrast'] for r in out) / len(out):+.4f}  "
            f"nll_h {sum(r['nll_h'] for r in out) / len(out):.3f}",
            flush=True,
        )
    json.dump(res, open(outp, "w", encoding="utf-8"), ensure_ascii=False)
