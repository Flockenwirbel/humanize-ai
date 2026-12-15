"""What is the human-vs-DeepSeek probe line? Four tests on the run1 probes (no API calls).

T1 tokens: per-token score s_t = h_t . w + b (text score = mean s_t) on test + Haiku texts. Split each text's score into
   token types (punctuation, function words, connectives, digits/latin, content) and report each type's share of the
   human-vs-DeepSeek gap; plus the token strings that add most to each side.
T2 logit lens: the direction pushed through the final norm and the unembedding: which next tokens it makes likelier.
T3 scrambling: test texts with sentences / clauses shuffled, and tokens shuffled within each clause; AUC and mean scores.
T6 directions: cosine between pooled, essay-only, zhihu-only, human-vs-Haiku probes and difference-of-means vectors.
usage: venv/bin/python probe_explain.py export.json run1   (env: MODEL, LAYERS_T1 default 12,24)
"""

import json
import os
import random
import re
import sys
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/shared-nvme/humanize/models/Qwen3-4B")
rows = json.load(open(sys.argv[1], encoding="utf-8"))
run = sys.argv[2]
LAYERS = [6, 12, 18, 24, 30, 36]
LT1 = [int(x) for x in os.environ.get("LAYERS_T1", "12,24").split(",")]
dev = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
lm = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
P = np.load(f"{run}/probes.npz")
W = {L: (P[f"w{L}"].astype(np.float32), float(P[f"b{L}"])) for L in LAYERS}
gen = np.array([r["gen"] for r in rows])
split = np.array([r["split"] for r in rows])
reg = np.array([r["register"] for r in rows])
res = {}


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort() + 1.0
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


WT = {L: (torch.tensor(W[L][0], device=dev), W[L][1]) for L in LAYERS}


@torch.no_grad()
def states(texts, layers, bs=8, maxlen=1024):
    """per text: (token strings, char offsets, {L: per-token probe scores s_t as numpy}) with the first token dropped"""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res_ = [None] * len(texts)
    for k in range(0, len(order), bs):
        b = order[k : k + bs]
        enc = tok(
            [texts[i] for i in b],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=maxlen,
            return_offsets_mapping=True,
        )
        offs = enc.pop("offset_mapping")
        enc = {x: v.to(dev) for x, v in enc.items()}
        hs = lm.model(**enc, output_hidden_states=True).hidden_states
        m = enc["attention_mask"].bool()
        for j, i in enumerate(b):
            pos = torch.where(m[j])[0][1:]
            ids = enc["input_ids"][j, pos].tolist()
            res_[i] = (
                [tok.decode([t]) for t in ids],
                offs[j, pos.cpu()].tolist(),
                {L: (hs[L][j, pos].float() @ WT[L][0] + WT[L][1]).cpu().numpy() for L in layers},
            )
    return res_


# --- T1: token types --------------------------------------------------------------------------------
PUN = set("，。、；：！？“”‘’（）《》—…「」『』·,.;:!?()[]\"' -~～")
FUNC = set(
    "的 了 是 在 这 那 把 被 就 也 都 还 又 和 与 而 但 却 只 不 没 很 得 地 着 过 吗 呢 吧 啊 呀 嘛 么 我 你 他 她 它 们 个 一 有 说 要 会 能 让 给 从 对 向 往 到 上 下 里 中 自己 这个 那个 这些 那些 这样 那样 什么 怎么 一个 一种 一些 没有 不是 就是 还是 可以 已经".split()
)
CONN = set(
    "但是 因为 所以 然后 而且 如果 虽然 不过 其实 当然 因此 于是 同时 另外 总之 首先 其次 最后 可是 甚至 尤其 并且 而是 或者 以及 只是 还有 毕竟 反而 何况 何况 换句话说 也就是说 总的来说 事实上 实际上".split()
)


def ttype(s):
    s = s.strip()
    if not s or all(c in PUN for c in s):
        return "punct"
    if s in CONN:
        return "connective"
    if s in FUNC:
        return "function"
    if re.fullmatch(r"[0-9A-Za-z.%]+", s):
        return "digit_latin"
    return "content"


idx = [i for i, r in enumerate(rows) if r["split"] in ("test", "extra")]
S = states([rows[i]["text"] for i in idx], LT1)
for L in LT1:
    per_text = defaultdict(lambda: defaultdict(float))  # (gen) -> type -> summed share of text score
    count = defaultdict(lambda: defaultdict(float))
    tokagg = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))  # gen -> token -> [sum s/n, occurrences]
    ntext = defaultdict(int)
    for (ts, _, hs), i in zip(S, idx):
        g = rows[i]["gen"]
        s = hs[L].astype(np.float64)
        n = len(s)
        ntext[g] += 1
        for t, v in zip(ts, s):
            ty = ttype(t)
            per_text[g][ty] += v / n
            count[g][ty] += 1 / n
            a = tokagg[g][t.strip() or t]
            a[0] += v / n
            a[1] += 1
    types = ["punct", "function", "connective", "digit_latin", "content"]
    contrib = {g: {ty: per_text[g][ty] / ntext[g] for ty in types} for g in ntext}
    share = {g: {ty: count[g][ty] / ntext[g] for ty in types} for g in ntext}
    gap = sum(contrib["human"].values()) - sum(contrib["deepseek"].values())
    t1 = {
        "text_score_mean": {g: round(sum(contrib[g].values()), 3) for g in contrib},
        "gap_human_minus_deepseek": round(gap, 3),
        "types": {
            ty: {
                "token_share_human": round(share["human"][ty], 4),
                "token_share_deepseek": round(share["deepseek"][ty], 4),
                "mean_token_score_human": round(contrib["human"][ty] / max(share["human"][ty], 1e-9), 2),
                "mean_token_score_deepseek": round(contrib["deepseek"][ty] / max(share["deepseek"][ty], 1e-9), 2),
                "share_of_gap": round((contrib["human"][ty] - contrib["deepseek"][ty]) / gap, 3),
            }
            for ty in types
        },
    }
    # tokens that add most to each side: summed per-text contribution, averaged over that gen's texts
    for g, sign, key in (("deepseek", 1, "top_deepseek_tokens"), ("human", -1, "top_human_tokens")):
        items = [(t, a[0] / ntext[g], a[1]) for t, a in tokagg[g].items() if a[1] >= 20]
        items.sort(key=lambda x: sign * x[1])
        t1[key] = [[t, round(c, 3), n] for t, c, n in items[:60]]
    res[f"T1_layer{L}"] = t1
    print(
        f"T1 layer {L}",
        json.dumps({k: v for k, v in t1.items() if not k.startswith("top")}, ensure_ascii=False),
        flush=True,
    )
del S
torch.cuda.empty_cache()

# --- T2: logit lens ----------------------------------------------------------------------------------
Wu = lm.lm_head.weight.float()
gamma = lm.model.norm.weight.float()
for L in (24, 30, 36):
    d = torch.tensor(W[L][0], device=dev)
    d = d / d.norm()
    logit = Wu @ (gamma * d)
    top = torch.topk(logit, 50).indices.tolist()
    bot = torch.topk(-logit, 50).indices.tolist()
    res[f"T2_layer{L}"] = {
        "human_ward_tokens": [tok.decode([t]) for t in top],
        "deepseek_ward_tokens": [tok.decode([t]) for t in bot],
    }
    print(f"T2 layer {L}", json.dumps(res[f"T2_layer{L}"], ensure_ascii=False), flush=True)

# --- T3: scrambling ------------------------------------------------------------------------------------
rng = random.Random(0)
test = [i for i in range(len(rows)) if split[i] == "test"]
pick = [i for i in test if reg[i] == "essay"]
zh = sorted({rows[i]["source_id"] for i in test if reg[i] == "zhihu"})
zh = set(rng.sample(zh, 150))
pick += [i for i in test if reg[i] == "zhihu" and rows[i]["source_id"] in zh]
SENT = re.compile(r"[^。！？!?]+[。！？!?”」』]*")
CLAU = re.compile(r"[^，。！？；：、!?;:]+[，。！？；：、!?;:”」』]*")


def shuffle_units(t, rx):
    u = rx.findall(t)
    rng.shuffle(u)
    return "".join(u)


def shuffle_tokens_in_clauses(t):
    out = []
    for c in CLAU.findall(t):
        body = c.rstrip("，。！？；：、!?;:”」』")
        tail = c[len(body) :]
        ids = tok(body, add_special_tokens=False)["input_ids"]
        rng.shuffle(ids)
        out.append(tok.decode(ids) + tail)
    return "".join(out)


variants = {
    "original": lambda t: t,
    "sentences_shuffled": lambda t: shuffle_units(t, SENT),
    "clauses_shuffled": lambda t: shuffle_units(t, CLAU),
    "tokens_shuffled_in_clause": shuffle_tokens_in_clauses,
}
t3 = {}
for name, f in variants.items():
    texts = [f(rows[i]["text"]) for i in pick]
    St = states(texts, [12, 24])
    t3[name] = {}
    for L in (12, 24):
        sc = np.array([float(st[2][L].mean()) for st in St])
        g_ = gen[pick]
        r_ = reg[pick]
        t3[name][f"layer{L}"] = {
            rr: {
                "auc": round(auc(sc[(g_ == "human") & (r_ == rr)], sc[(g_ == "deepseek") & (r_ == rr)]), 4),
                "mean_human": round(float(sc[(g_ == "human") & (r_ == rr)].mean()), 2),
                "mean_deepseek": round(float(sc[(g_ == "deepseek") & (r_ == rr)].mean()), 2),
            }
            for rr in ("essay", "zhihu")
        }
    print("T3", name, json.dumps(t3[name]), flush=True)
    if name == "tokens_shuffled_in_clause":
        t3["example"] = texts[0][:200]
res["T3"] = t3

# --- T6: directions --------------------------------------------------------------------------------------
X = np.load(f"{run}/feats.npy")


def fit(Xtr, ytr, lam=1e-4):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = torch.tensor((Xtr - mu) / sd, device=dev)
    t = torch.tensor(ytr, dtype=torch.float32, device=dev)
    w = torch.zeros(A.shape[1], device=dev, requires_grad=True)
    b = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(A @ w + b, t) + lam * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().cpu().numpy() / sd


def cos(a, b):
    return round(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 3)


tr = split == "train"
y = (gen == "human").astype(int)
t6 = {}
for j, L in enumerate(LAYERS):
    F = X[:, j]
    sd = F[tr].std(0) + 1e-6  # compare directions in the standardized space of the pooled training data
    m_e, m_z = tr & (reg == "essay"), tr & (reg == "zhihu")
    m_h = (tr & (reg == "essay") & (gen == "human")) | (gen == "haiku")
    dirs = {
        "pooled": W[L][0],
        "essay_only": fit(F[m_e], y[m_e]),
        "zhihu_only": fit(F[m_z], y[m_z]),
        "human_vs_haiku": fit(F[m_h], y[m_h]),
    }
    means = {
        "dm_essay": F[m_e & (y == 1)].mean(0) - F[m_e & (y == 0)].mean(0),
        "dm_zhihu": F[m_z & (y == 1)].mean(0) - F[m_z & (y == 0)].mean(0),
        "dm_haiku": F[m_h & (y == 1)].mean(0) - F[gen == "haiku"].mean(0),
    }
    z = {k: v * sd for k, v in dirs.items()} | {k: v / sd for k, v in means.items()}
    keys = list(z)
    t6[f"layer{L}"] = {f"{a}~{b}": cos(z[a], z[b]) for n, a in enumerate(keys) for b in keys[n + 1 :]}
    print(f"T6 layer {L}", json.dumps(t6[f"layer{L}"]), flush=True)
res["T6"] = t6
json.dump(res, open(f"{run}/explain.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("done", flush=True)
