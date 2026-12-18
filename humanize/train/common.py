"""Shared pieces of the three trainers (SFT, DPO, GRPO): student prompt encoding, model + LoRA setup, LR schedule and
response log-probs. GPU box only (torch, transformers, peft)."""

import math

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM

from ..prompts import PROMPT, REG


def prompt_ids(tok, reg, text):
    """Token ids of the student chat prompt for one draft (thinking off), ending at the assistant turn."""
    msgs = [{"role": "user", "content": PROMPT.format(reg=REG[reg], text=text)}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(p, add_special_tokens=False)["input_ids"]


def target_ids(tok, target):
    return tok(target + "<|im_end|>", add_special_tokens=False)["input_ids"]


def encode(tok, reg, inp, target, maxlen):
    """(prompt + response ids truncated to maxlen, number of prompt tokens)."""
    pi = prompt_ids(tok, reg, inp)
    return (pi + target_ids(tok, target))[:maxlen], len(pi)


def response_logp(model, ids, np_, reduction):
    """log p(response tokens | prefix): reduction 'none' per token, 'sum' total. lm_head only on response positions."""
    x = torch.tensor([ids], device="cuda")
    h = model.base_model.model.model(input_ids=x, use_cache=False).last_hidden_state[0, np_ - 1 : -1]
    lg = model.base_model.model.lm_head(h).float()
    return -F.cross_entropy(lg, x[0, np_:], reduction=reduction)


def load_policy(model_path, rank, base_adapter=None, init_adapter=None):
    """Base model (+ base_adapter merged in memory) on the GPU with gradient checkpointing, plus a trainable LoRA:
    init_adapter continued, or a fresh one of the given rank. With the adapter disabled the model is the reference."""
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    if base_adapter:
        model = PeftModel.from_pretrained(model, base_adapter).merge_and_unload()
    model = model.cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    if init_adapter:
        return PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    return get_peft_model(
        model,
        LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"),
    )


def cosine_schedule(opt, warmup, total):
    """Linear warm-up over `warmup` optimizer steps, then cosine decay to 0 at `total`."""
    total = max(1, total)
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))
    )
