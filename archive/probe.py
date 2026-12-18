"""Linear probes on frozen Qwen3-4B activations: human vs DeepSeek (essay, zhihu), Haiku essays as an unseen generator.

1. extract: mean-pooled hidden states (first token excluded) at LAYERS for every text -> feats.npy
2. probes: L2 logistic regression per layer (lambda chosen on a source-split slice of train), trained on
   pooled / essay-only / zhihu-only; difference-of-means direction; surface baseline (length, punctuation, sentence length).
   Reports test AUC, matched-pair accuracy (human scored above its own DeepSeek twin), cross-register, Haiku AUC.
3. spans: best layer by validation AUC; per-token score s_t = h_t . w + b (text logit = mean of s_t; >0 = human-ward)
   on all test + Haiku texts, averaged per clause -> clauses.jsonl, and report.md with the extreme clauses.
usage: venv/bin/python probe.py export.json out_dir   (env: MODEL, MAXLEN, BS, LAYERS)
"""

import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/shared-nvme/humanize/models/Qwen3-4B")
MAXLEN = int(os.environ.get("MAXLEN", 1024))
BS = int(os.environ.get("BS", 8))
LAYERS = [int(x) for x in os.environ.get("LAYERS", "6,12,18,24,30,36").split(",")]
rows = json.load(open(sys.argv[1], encoding="utf-8"))
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
dev = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()


def batches(idx):
    idx = sorted(idx, key=lambda i: len(rows[i]["text"]))
    for k in range(0, len(idx), BS):
        yield idx[k : k + BS]


@torch.no_grad()
def forward(ids_):
    enc = tok(
        [rows[i]["text"] for i in ids_],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAXLEN,
        return_offsets_mapping=True,
    )
    offs = enc.pop("offset_mapping")
    enc = {k: v.to(dev) for k, v in enc.items()}
    hs = model(**enc, output_hidden_states=True).hidden_states
    mask = enc["attention_mask"].clone()
    first = mask.float().argmax(1)  # first real token (padding may be on the left)
    mask[torch.arange(len(ids_)), first] = 0
    return hs, mask, offs


# --- 1. features ---------------------------------------------------------------------------------
fp = f"{out}/feats.npy"
if os.path.exists(fp):
    X = np.load(fp)
else:
    X = np.zeros((len(rows), len(LAYERS), model.config.hidden_size), dtype=np.float32)
    t0 = time.time()
    for n, b in enumerate(batches(range(len(rows)))):
        hs, mask, _ = forward(b)
        m = mask.unsqueeze(-1).float()
        for j, L in enumerate(LAYERS):
            X[b, j] = ((hs[L].float() * m).sum(1) / m.sum(1)).cpu().numpy()
        if n % 100 == 0:
            print(f"extract {n * BS}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    np.save(fp, X)
y = np.array([1 if r["gen"] == "human" else 0 for r in rows])
reg = np.array([r["register"] for r in rows])
split = np.array([r["split"] for r in rows])
src = np.array([r["source_id"] for r in rows])
gen = np.array([r["gen"] for r in rows])


# --- 2. probes -----------------------------------------------------------------------------------
def auc(pos, neg):
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort() + 1.0
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def fit(Xtr, ytr, lam):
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
    w_raw = w.detach().cpu().numpy() / sd
    return w_raw, float(b.item() - (w_raw * mu).sum())


def score(Xs, wb):
    return Xs @ wb[0] + wb[1]


rng = np.random.RandomState(0)
tr_src = np.unique(src[split == "train"])
val_src = set(rng.choice(tr_src, len(tr_src) // 10, replace=False))
is_val = np.array([s in val_src for s in src]) & (split == "train")
is_fit = (split == "train") & ~is_val


def train(F, sel_reg):
    """lambda by validation AUC, then refit on all train rows of sel_reg"""
    m_fit = is_fit & np.isin(reg, sel_reg)
    m_val = is_val & np.isin(reg, sel_reg)
    best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        wb = fit(F[m_fit], y[m_fit], lam)
        s = score(F[m_val], wb)
        a = auc(s[y[m_val] == 1], s[y[m_val] == 0])
        if best is None or a > best[0]:
            best = (a, lam)
    m_tr = (split == "train") & np.isin(reg, sel_reg)
    return fit(F[m_tr], y[m_tr], best[1]), best


def evaluate(F, wb):
    s = score(F, wb)
    res = {}
    for r_ in ("essay", "zhihu"):
        m = (split == "test") & (reg == r_)
        res[f"auc_{r_}"] = round(auc(s[m & (y == 1)], s[m & (y == 0)]), 4)
        h = {src[i]: s[i] for i in np.where(m & (gen == "human"))[0]}
        d = {src[i]: s[i] for i in np.where(m & (gen == "deepseek"))[0]}
        res[f"pair_{r_}"] = round(np.mean([h[k] > d[k] for k in h if k in d]), 4)
    mh = (split == "test") & (reg == "essay") & (gen == "human")
    res["auc_haiku"] = round(auc(s[mh], s[gen == "haiku"]), 4)
    return res


PUN = "，。、；：！？“”‘’（）《》—…「」·"


def surface(t):
    n = len(t)
    sents = [x for x in re.split(r"[。！？!?]", t) if x]
    sl = [len(x) for x in sents] or [0]
    return [math.log(n), np.mean(sl), np.std(sl), sum(c.isascii() for c in t) / n, sum(c.isdigit() for c in t) / n] + [
        t.count(c) / n for c in PUN
    ]


results = {
    "layers": LAYERS,
    "n": {k: int(v) for k, v in zip(*np.unique(split + "/" + reg + "/" + gen, return_counts=True))},
}
S = np.array([surface(r["text"]) for r in rows], dtype=np.float32)
wb, best = train(S, ["essay", "zhihu"])
results["surface"] = evaluate(S, wb) | {"val_auc": round(best[0], 4)}
print("surface", results["surface"], flush=True)
probes = {}
for j, L in enumerate(LAYERS):
    F = X[:, j]
    row = {}
    for name, regs in (("pooled", ["essay", "zhihu"]), ("essay_only", ["essay"]), ("zhihu_only", ["zhihu"])):
        wb, best = train(F, regs)
        row[name] = evaluate(F, wb) | {"val_auc": round(best[0], 4), "lambda": best[1]}
        if name == "pooled":
            probes[L] = (wb, best[0])
    m = split == "train"
    d = F[m & (y == 1)].mean(0) - F[m & (y == 0)].mean(0)
    row["diff_means"] = evaluate(F, (d, 0.0))
    results[f"layer{L}"] = row
    print(f"layer {L}", json.dumps(row), flush=True)
json.dump(results, open(f"{out}/results.json", "w"), indent=1)

# --- 3. spans and patterns -------------------------------------------------------------------------
np.savez(
    f"{out}/probes.npz",
    **{f"w{k}": v[0][0] for k, v in probes.items()},
    **{f"b{k}": np.array(v[0][1]) for k, v in probes.items()},
)
L = int(os.environ.get("SPAN_LAYER") or max(probes, key=lambda k: probes[k][1]))
w, b0 = probes[L][0]
wt = torch.tensor(w, device=dev)
print(f"spans at layer {L}", flush=True)
idx = [i for i, r in enumerate(rows) if r["split"] in ("test", "extra")]
CL = re.compile(r"[^，。！？；：、…—!?;:]+[，。！？；：、…—!?;:”」』]*")
recs, vecs = (
    [],
    [],
)  # one per clause with >= 3 tokens: (row id, clause text, score); vec = mean state minus its text's mean
with open(f"{out}/clauses_L{L}.jsonl", "w", encoding="utf-8") as fo:
    for bt in batches(idx):
        hs, mask, offs = forward(bt)
        H = hs[L].float()
        st = (H @ wt + b0).cpu().numpy()
        mk = mask.cpu().numpy()
        for k, i in enumerate(bt):
            t = rows[i]["text"]
            pos = [p for p in range(st.shape[1]) if mk[k, p]]
            o = np.array([int(offs[k, p, 0]) for p in pos])
            hm = H[k, pos].mean(0)
            clauses = []
            for mt in CL.finditer(t):
                sel = [pos[j] for j in np.where((o >= mt.start()) & (o < mt.end()))[0]]
                if sel:
                    s = float(st[k, sel].mean())
                    clauses.append([mt.group(), round(s, 3), len(sel)])
                    if len(sel) >= 3:
                        recs.append((i, mt.group(), s))
                        vecs.append((H[k, sel].mean(0) - hm).half().cpu())
            fo.write(
                json.dumps(
                    {
                        "id": i,
                        "gen": rows[i]["gen"],
                        "register": rows[i]["register"],
                        "source_id": rows[i]["source_id"],
                        "score": round(float(st[k, pos].mean()), 3),
                        "clauses": clauses,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
V = torch.stack(vecs).float().to(dev)
sc = np.array([r[2] for r in recs])
g_ = np.array([rows[r[0]]["gen"] for r in recs])
Q = float(os.environ.get("TAIL", 0.05))
K = int(os.environ.get("K", 12))


def kmeans(Z, k, it=50, seed=0):
    Z = torch.nn.functional.normalize(Z, dim=1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = Z[torch.randperm(len(Z), generator=g)[:k].to(dev)]
    for _ in range(it):
        a = (Z @ C.T).argmax(1)
        C = torch.nn.functional.normalize(
            torch.stack([Z[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)]), dim=1
        )
    return a.cpu().numpy(), (Z @ C.T).cpu().numpy()


patterns = {}
for side, gsel, tail in (
    ("deepseek_ward", "deepseek", sc <= np.quantile(sc[g_ == "deepseek"], Q)),
    ("human_ward", "human", sc >= np.quantile(sc[g_ == "human"], 1 - Q)),
):
    m = np.where((g_ == gsel) & tail)[0]
    a, sim = kmeans(V[m], K)
    groups = []
    for j in range(K):
        mem = m[a == j]
        if not len(mem):
            continue
        near = mem[np.argsort(-sim[a == j, j])]
        texts = {recs[x][0] for x in mem}
        groups.append(
            {
                "size": int(len(mem)),
                "texts": len(texts),
                "mean_score": round(float(sc[mem].mean()), 2),
                "registers": {r_: sum(rows[x]["register"] == r_ for x in texts) for r_ in ("essay", "zhihu")},
                "central": [recs[x][1] for x in near[:15]],
                "random": [recs[x][1] for x in np.random.RandomState(j).permutation(mem)[:10]],
            }
        )
    patterns[side] = sorted(groups, key=lambda g: -g["size"])
    # how often each gen produces clauses this far out, per 100 clauses
    patterns[side + "_rate"] = {
        gg: round(100 * float((tail & (g_ == gg)).sum()) / max(1, (g_ == gg).sum()), 2)
        for gg in ("human", "deepseek", "haiku")
    }
json.dump(
    {"layer": L, "tail": Q, "k": K} | patterns,
    open(f"{out}/patterns_L{L}.json", "w", encoding="utf-8"),
    ensure_ascii=False,
    indent=1,
)
print("done", flush=True)
