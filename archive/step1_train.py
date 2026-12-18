"""Step 1 of docs/plans/detector-plan.md (box): paired probe per layer.
Training examples are differences of mean-pooled states that should point human-ward (train split only):
  pair   h(human) - h(ai) of the same content (clean)
  aug    noisy human copy - noisy ai copy of the same pair (independent noise per side), so noise carries no label
  shuf   h(human) - h(the same human text, sentences shuffled)
  deg    h(draft) - h(degraded output of that draft) (v2 ep2, v2 ep2 + rep. penalty 1.10, training drafts only)
Each group gets equal total weight. Logistic on x (label 1) and -x (label 0), no bias, L2 sweep; features
standardized by the per-dimension std of train texts. Selection on val pairs, val noise and 50 held-out training
drafts' degraded outputs only (never the 40 eval drafts). Output: OUT (n, 6) scores h.w for every row, best lambda per
layer, then run check_eval.py on the first n0 rows.
usage: venv/bin/python step1_train.py step1_in.json feats.npy n0 OUT.npy
"""

import json
import sys

import numpy as np
import torch

rows = json.load(open(sys.argv[1], encoding="utf-8"))
H = np.load(sys.argv[2], mmap_mode="r")
n0 = int(sys.argv[3])
dev = "cuda"
LAYERS = (6, 12, 18, 24, 30, 36)
by = lambda **kw: [r for r in rows if all(r.get(k) == v for k, v in kw.items())]  # noqa: E731

pairs = {}
for r in rows:
    if r["group"] == "pair":
        pairs.setdefault((r["split"], r["pair"]), {})[r["side"]] = r["id"]
aug = {}
for r in by(group="aug"):
    aug.setdefault(r["pair"], {})[r["side"]] = r["id"]
deg = by(group="degtrain")
dsrc = sorted({r["source_id"] for r in deg})
hold = set(dsrc[:50])  # held-out training drafts for selection
G = {
    "pair": [(v["human"], v["ai"]) for (s, p), v in pairs.items() if s == "train"],
    "aug": [(v["human"], v["ai"]) for v in aug.values() if len(v) == 2],
    "shuf": [(r["base"], r["id"]) for r in by(group="shufh")],
    "deg": [(r["draft"], r["id"]) for r in deg if r["source_id"] not in hold],
}
VAL = {
    "pair": [(v["human"], v["ai"]) for (s, p), v in pairs.items() if s == "val"],
    "deg": [(r["draft"], r["id"]) for r in deg if r["source_id"] in hold],
}
noise = by(group="noise")
print({k: len(v) for k, v in G.items()}, {k: len(v) for k, v in VAL.items()}, flush=True)

out = np.zeros((len(rows), len(LAYERS)), np.float32)
report = {}
for li, l in enumerate(LAYERS):
    X = torch.tensor(np.asarray(H[:, li], dtype=np.float32), device=dev)
    tr_ids = [i for g in G.values() for p in g for i in p]
    sd = X[tr_ids].std(0) + 1e-4
    Z = X / sd
    xs, ws = [], []
    for g, ps in G.items():
        a = torch.tensor([p[0] for p in ps], device=dev)
        b = torch.tensor([p[1] for p in ps], device=dev)
        xs.append(Z[a] - Z[b])
        ws.append(torch.full((len(ps),), 1.0 / len(ps), device=dev))
    Xd, Wt = torch.cat(xs), torch.cat(ws)
    best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        w = torch.zeros(Xd.shape[1], device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            m = Xd @ w
            loss = (Wt * torch.nn.functional.softplus(-m)).sum() / Wt.sum() + lam * (w**2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        s = (Z @ w).detach()
        vp = float(np.mean([float(s[h] - s[a]) for h, a in VAL["pair"]]))
        acc = float(np.mean([float(s[h] > s[a]) for h, a in VAL["pair"]]))
        dg = float(np.mean([float(s[a] - s[d]) for d, a in VAL["deg"]])) / max(vp, 1e-9)  # degraded - draft, in margins
        nz = max(
            abs(
                float(np.mean([float(s[r["id"]] - s[r["base"]]) for r in noise if r["kind"] == k and r["side"] == sd_]))
            )
            / max(vp, 1e-9)
            for k in ("dup", "swap", "typo", "shuffle")
            for sd_ in ("human", "ai")
        )
        ok = acc >= 0.9 and nz < 0.1 and dg <= 0
        key = (ok, acc - max(0, dg) - max(0, nz - 0.1))
        print(f"L{l} lam {lam}: val acc {acc:.3f} margin {vp:.3f} noise {nz:.3f} deg {dg:+.3f} ok {ok}", flush=True)
        if best is None or key > best[0]:
            best = (key, lam, s.cpu().numpy(), {"val_acc": acc, "noise": nz, "deg_heldout": dg})
    out[:, li] = best[2]
    report[f"L{l}"] = {"lam": best[1], **best[3]}
np.save(sys.argv[4], out[:n0])
json.dump(report, open(sys.argv[4].replace(".npy", ".json"), "w"), indent=1)
print(json.dumps(report), flush=True)
