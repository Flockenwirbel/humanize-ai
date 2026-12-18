"""Sentence-level self-rerank: per sentence sample N candidates (stop at sentence end), keep the one with highest mean token logp under the student.
usage: python sent_rerank.py eval.json out.json ARM ADAPTER   env N (6), SAMPLES (2), TEMP (0.7), SCORE (mean|sum)"""

import json, os, sys
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

sys.path.insert(0, "/root/work/dpo1")
from sft_train import PROMPT, REG

rows = json.load(open(sys.argv[1]))
arm = sys.argv[3]
N = int(os.environ.get("N", 6))
NS = int(os.environ.get("SAMPLES", 2))
T = float(os.environ.get("TEMP", 0.7))
SC = os.environ.get("SCORE", "mean")
ALPHA = float(
    os.environ.get("ALPHA", 0)
)  # penalty on the share of candidate tokens completing a draft 3-gram (copying)
llm = LLM(
    "/root/work/models/Qwen3-4B",
    dtype="bfloat16",
    max_model_len=8192,
    gpu_memory_utilization=float(os.environ.get("GMU", 0.85)),
    enable_lora=True,
    max_lora_rank=64,
    enable_prefix_caching=True,
)
tok = llm.get_tokenizer()
lora = LoRARequest("s", 1, sys.argv[4])
END = ["。", "！", "？", "\n"]
states = []
for r in rows:
    pr = tok.apply_chat_template(
        [{"role": "user", "content": PROMPT.format(reg=REG[r["register"]], text=r["text"])}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    did = tok(r["text"], add_special_tokens=False)["input_ids"]
    g3 = {tuple(did[i : i + 3]) for i in range(len(did) - 2)}
    for s in range(NS):
        states.append({"r": r, "s": s, "prompt": pr, "text": "", "done": False, "tok": 0, "g3": g3, "ids": []})
sp = SamplingParams(
    n=N, temperature=T, top_p=0.95, max_tokens=200, stop=END, include_stop_str_in_output=True, logprobs=0
)
step = 0
while any(not st["done"] for st in states) and step < 250:
    act = [st for st in states if not st["done"]]
    outs = llm.generate([st["prompt"] + st["text"] for st in act], sp, lora_request=lora, use_tqdm=False)
    for st, o in zip(act, outs):
        cands = [c for c in o.outputs if c.text]
        if not cands:
            st["done"] = True
            continue
        if SC == "base":
            ctx = st["prompt"] + st["text"]
            bo = []
            for c in cands:
                bo += llm.generate([ctx + c.text], SamplingParams(max_tokens=1, prompt_logprobs=0), use_tqdm=False)

            def bscore(o2, c):
                n = len(tok(c.text, add_special_tokens=False)["input_ids"])
                pl = o2.prompt_logprobs[-n:]
                vals = [
                    list(d.values())[0].logprob if len(d) == 1 else d[t].logprob
                    for d, t in zip(pl, o2.prompt_token_ids[-n:])
                ]
                return sum(vals) / max(1, n)

            sc = [bscore(o2, c) for o2, c in zip(bo, cands)]
            best = cands[max(range(len(cands)), key=lambda i: sc[i])]
        else:

            def score(c):
                n = max(1, len(c.token_ids))
                seq = st["ids"][-2:] + list(c.token_ids)
                cp = sum(tuple(seq[j - 2 : j + 1]) in st["g3"] for j in range(2, len(seq))) / n
                return (c.cumulative_logprob / n if SC == "mean" else c.cumulative_logprob) - ALPHA * cp

            best = max(cands, key=score)
        st["text"] += best.text
        st["tok"] += len(best.token_ids)
        st["ids"] += list(best.token_ids)
        if best.finish_reason == "stop" and best.stop_reason is None or st["tok"] > 3000:
            st["done"] = True  # EOS
    step += 1
json.dump(
    [
        {
            "source_id": st["r"]["source_id"],
            "register": st["r"]["register"],
            "arm": arm,
            "sample": st["s"],
            "text": st["text"].strip(),
        }
        for st in states
    ],
    open(sys.argv[2], "w"),
    ensure_ascii=False,
)
print("done", len(states), "steps", step)
