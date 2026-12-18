"""Independent human-vs-DeepSeek detector that never looks at Qwen states: logistic regression on character 1-3-gram rates.

train: vocabulary = top V char n-grams in the train split; features = count / text length, standardized; L2 logistic (LBFGS, GPU);
       lambda from a source-split validation slice. Reports test AUC per register and Haiku AUC; saves ngram_det.pt.
score: JSON list of {"key", "text"} -> {"key": score} (> 0 = human-ward).
usage: venv/bin/python ngram_det.py train export2.json OUTDIR   |   venv/bin/python ngram_det.py score OUTDIR in.json out.json
"""

import json
import sys
from collections import Counter

import numpy as np
import torch

V = 50000
dev = "cuda"


def grams(t):
    return [t[i : i + n] for n in (1, 2, 3) for i in range(len(t) - n + 1)]


def featurize(texts, vocab):
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for r, t in enumerate(texts):
        c = Counter(grams(t))
        for g, n in c.items():
            j = vocab.get(g)
            if j is not None:
                X[r, j] = n / max(len(t), 1)
    return X


def auc(pos, neg):
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort() + 1.0
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit(X, y, lam):
    A = torch.tensor(X, device=dev)
    t = torch.tensor(y, dtype=torch.float32, device=dev)
    w = torch.zeros(A.shape[1], device=dev, requires_grad=True)
    b = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(A @ w + b, t) + lam * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().cpu().numpy(), float(b.item())


if sys.argv[1] == "train":
    rows = json.load(open(sys.argv[2], encoding="utf-8"))
    out = sys.argv[3]
    tr = [r for r in rows if r["split"] == "train" and r["gen"] in ("human", "deepseek")]
    cnt = Counter()
    for r in tr:
        cnt.update(set(grams(r["text"])))
    vocab = {g: j for j, (g, _) in enumerate(cnt.most_common(V))}
    Xall = featurize([r["text"] for r in rows], vocab)
    trm = np.array([r["split"] == "train" and r["gen"] in ("human", "deepseek") for r in rows])
    mu, sd = Xall[trm].mean(0), Xall[trm].std(0) + 1e-6
    Z = (Xall - mu) / sd
    y = np.array([r["gen"] == "human" for r in rows], dtype=np.float32)
    srcs = sorted({r["source_id"] for r in tr})
    rng = np.random.RandomState(0)
    val = set(rng.choice(srcs, len(srcs) // 10, replace=False))
    isval = np.array([r["source_id"] in val for r in rows]) & trm
    isfit = trm & ~isval
    best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        w, b = fit(Z[isfit], y[isfit], lam)
        s = Z[isval] @ w + b
        a = auc(s[y[isval] == 1], s[y[isval] == 0])
        if best is None or a > best[0]:
            best = (a, lam)
    w, b = fit(Z[trm], y[trm], best[1])
    s = Z @ w + b
    res = {"val_auc": round(best[0], 4), "lambda": best[1]}
    for reg in ("essay", "zhihu"):
        m = np.array([r["split"] == "test" and r["register"] == reg for r in rows])
        res[f"auc_{reg}"] = round(auc(s[m & (y == 1)], s[m & (y == 0)]), 4)
    mh = np.array([r["split"] == "test" and r["register"] == "essay" and r["gen"] == "human" for r in rows])
    res["auc_haiku"] = round(auc(s[mh], s[np.array([r["gen"] == "haiku" for r in rows])]), 4)
    torch.save({"vocab": vocab, "mu": mu, "sd": sd, "w": w, "b": b}, f"{out}/ngram_det.pt")
    json.dump(res, open(f"{out}/ngram_det.json", "w"), indent=1)
    print("ngram detector", res, flush=True)
else:
    ck = torch.load(f"{sys.argv[2]}/ngram_det.pt", weights_only=False)
    rows = json.load(open(sys.argv[3], encoding="utf-8"))
    Z = (featurize([r["text"] for r in rows], ck["vocab"]) - ck["mu"]) / ck["sd"]
    s = Z @ ck["w"] + ck["b"]
    json.dump({r["key"]: round(float(v), 4) for r, v in zip(rows, s)}, open(sys.argv[4], "w"), ensure_ascii=False)
    print(f"scored {len(rows)}", flush=True)
