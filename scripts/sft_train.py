"""LoRA SFT of the direct writer (Qwen3-4B): DeepSeek-style input -> human target. Loss on the target tokens only.

usage (box): venv2/bin/python sft_train.py train.jsonl val.jsonl out_dir
env: MODEL, LR (1e-4), EPOCHS (1), RANK (32), ACCUM (8), MAXLEN (3072), EVAL_EVERY (100)
"""

import json
import math
import os
import random
import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
LR, EPOCHS = float(os.environ.get("LR", 1e-4)), int(os.environ.get("EPOCHS", 1))
RANK, ACCUM = int(os.environ.get("RANK", 32)), int(os.environ.get("ACCUM", 8))
MAXLEN, EVAL_EVERY = int(os.environ.get("MAXLEN", 3072)), int(os.environ.get("EVAL_EVERY", 100))
MASKCOPY = int(os.environ.get("MASKCOPY", 0))
REG = {"essay": "报纸副刊散文", "zhihu": "知乎回答"}
PROMPT = (
    "把下面这篇{reg}改写成一篇读起来像真人写的{reg}：保留全部事实、观点和先后经过，篇幅相近。直接输出全文。\n\n{text}"
)
if os.environ.get("TASK") == "list":  # list writer (2026-12-07): input = fact list of the text, not the text
    PROMPT = "根据下面的要点和细节，写一篇{reg}。要点和细节都要写到。直接输出全文。\n\n{text}"

tok = AutoTokenizer.from_pretrained(MODEL)


def encode(x):
    msgs = [{"role": "user", "content": PROMPT.format(reg=REG[x["register"]], text=x["input"])}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    ti = tok(x["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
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
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    if os.environ.get("INIT_ADAPTER"):  # continue training an existing adapter (best-of-N rounds)
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, os.environ["INIT_ADAPTER"], is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=RANK, lora_alpha=2 * RANK, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"
            ),
        )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    total = EPOCHS * len(tr) // ACCUM
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 20) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total))))
    )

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
