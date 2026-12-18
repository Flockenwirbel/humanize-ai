"""LoRA SFT of the direct writer (Qwen3-4B): DeepSeek-style input -> human target. Loss on the target tokens only.

usage (box): PYTHONPATH=/root/work/hz venv2/bin/python -m humanize.train.sft train.jsonl val.jsonl out_dir
rows: {register, input, target}. The prompt is humanize/prompts.py PROMPT (env TASK=list: the list-writer prompt).
env: MODEL, LR (1e-4), EPOCHS (1), RANK (32), ACCUM (8), MAXLEN (3072), EVAL_EVERY (100), MASKCOPY (0), INIT_ADAPTER,
     SLICE_LOSS, SAVE_EVERY (1), NO_FINAL
"""

import json
import os
import random
import sys
import time

import torch
from transformers import AutoTokenizer

from ..config import MODEL
from .common import cosine_schedule, load_policy, prompt_ids, target_ids

LR, EPOCHS = float(os.environ.get("LR", 1e-4)), int(os.environ.get("EPOCHS", 1))
RANK, ACCUM = int(os.environ.get("RANK", 32)), int(os.environ.get("ACCUM", 8))
MAXLEN, EVAL_EVERY = int(os.environ.get("MAXLEN", 3072)), int(os.environ.get("EVAL_EVERY", 100))
MASKCOPY = int(os.environ.get("MASKCOPY", 0))

tok = AutoTokenizer.from_pretrained(MODEL)


def encode(x):
    pi = prompt_ids(tok, x["register"], x["input"])
    ti = target_ids(tok, x["target"])
    ids = (pi + ti)[:MAXLEN]
    tl = list(ti)
    if MASKCOPY:  # no loss on a target token that completes a MASKCOPY-token n-gram of the prompt (draft): never train copying runs
        grams = {tuple(pi[k : k + MASKCOPY]) for k in range(len(pi) - MASKCOPY + 1)}
        for j in range(MASKCOPY - 1, len(ti)):
            if tuple(ti[j - MASKCOPY + 1 : j + 1]) in grams:
                tl[j] = -100
    lab = ([-100] * len(pi) + tl)[:MAXLEN]
    return ids, lab


if __name__ == "__main__":
    tr = [encode(json.loads(l)) for l in open(sys.argv[1], encoding="utf-8")]
    va = [encode(json.loads(l)) for l in open(sys.argv[2], encoding="utf-8")]
    out = sys.argv[3]
    os.makedirs(out, exist_ok=True)
    # INIT_ADAPTER: continue training an existing adapter (best-of-N rounds)
    model = load_policy(MODEL, RANK, init_adapter=os.environ.get("INIT_ADAPTER"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    sched = cosine_schedule(opt, 20, EPOCHS * len(tr) // ACCUM)

    SLICE = (
        os.environ.get("SLICE_LOSS") == "1"
    )  # lm_head + CE only on target positions (same loss, far less memory; 8B on 24 GB)

    def loss_of(ids, lab):
        i = torch.tensor([ids], device="cuda")
        y = torch.tensor([lab], device="cuda")
        if not SLICE:
            return model(input_ids=i, labels=y).loss
        n = next(k for k, v in enumerate(lab) if v != -100)  # first target token
        h = model.base_model.model.model(input_ids=i, use_cache=False).last_hidden_state[:, n - 1 : -1]
        logits = model.base_model.model.lm_head(h).float()
        return torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y[0, n:])

    @torch.no_grad()
    def val_loss():
        model.eval()
        v = sum(loss_of(*x).item() for x in va) / len(va)
        model.train()
        return v

    log = open(f"{out}/log.jsonl", "a")
    print(json.dumps({"step": 0, "val": round(val_loss(), 4)}), file=log, flush=True)
    step, t0, run = 0, time.time(), []
    model.train()
    for ep in range(EPOCHS):
        order = list(range(len(tr)))
        random.Random(ep).shuffle(order)
        for k, j in enumerate(order):
            loss = loss_of(*tr[j]) / ACCUM
            loss.backward()
            run.append(loss.item() * ACCUM)
            if (k + 1) % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 10 == 0:
                    print(
                        json.dumps(
                            {"step": step, "train": round(sum(run) / len(run), 4), "s": round(time.time() - t0)}
                        ),
                        file=log,
                        flush=True,
                    )
                    run = []
                if step % EVAL_EVERY == 0:
                    print(json.dumps({"step": step, "val": round(val_loss(), 4)}), file=log, flush=True)
        if (ep + 1) % int(os.environ.get("SAVE_EVERY", 1)) == 0:  # SAVE_EVERY=n: keep only every n-th epoch (disk)
            model.save_pretrained(f"{out}/adapter_ep{ep + 1}")
            tok.save_pretrained(f"{out}/adapter_ep{ep + 1}")
    print(json.dumps({"step": step, "val": round(val_loss(), 4), "done": True}), file=log, flush=True)
    if (
        os.environ.get("NO_FINAL") != "1"
    ):  # NO_FINAL=1: skip the final copy (same weights as the last adapter_ep), saves disk
        model.save_pretrained(f"{out}/adapter")
        tok.save_pretrained(f"{out}/adapter")
