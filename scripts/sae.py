"""Sparse autoencoder on Qwen3-4B activations at one layer, then: which features separate human from DeepSeek text.

stages (run in order; each reuses the previous one's files in OUT):
  extract  per-token states (first token of each text dropped) of TRAIN texts -> acts.npy (fp16), up to MAX_TOKENS,
           essay texts all, zhihu texts sampled to fill the rest
  train    TopK SAE (Gao et al. 2024): f = TopK(ReLU(W_enc (x_n - b_dec) + b_enc)), x_hat = W_dec f + b_dec, MSE;
           x_n = (x - mu) / s with s the mean norm; decoder rows kept at unit norm -> sae.pt
  analyze  test + Haiku texts through the SAE: per feature, share of tokens it fires on in human / DeepSeek / Haiku texts
           (per register); its contribution to the layer's probe score (s * f_i * W_dec[i] . w); top contexts for the
           most lopsided features; reconstruction quality and probe AUC on reconstructed states -> features.json
usage: venv/bin/python sae.py STAGE export.json probes.npz OUT   (env: LAYER 18, MAX_TOKENS 3e6, NF 16384, K 64, STEPS 8000)
"""

import json
import os
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

stage, exp, probes, OUT = sys.argv[1:5]
MODEL = os.environ.get("MODEL", "/root/shared-nvme/humanize/models/Qwen3-4B")
LAYER = int(os.environ.get("LAYER", 18))
MAX_TOKENS = int(float(os.environ.get("MAX_TOKENS", 3e6)))
NF = int(os.environ.get("NF", 16384))
K = int(os.environ.get("K", 64))
STEPS = int(os.environ.get("STEPS", 8000))
BS = 4096
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
os.makedirs(OUT, exist_ok=True)
rows = json.load(open(exp, encoding="utf-8"))
D = 2560


def load_lm():
    tok = AutoTokenizer.from_pretrained(MODEL)
    lm = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
    return tok, lm


@torch.no_grad()
def run_texts(tok, lm, idx, fn, bs=8, maxlen=1024):
    """fn(row index, token ids, char offsets, states[T, D] float32 on GPU) for each text, first token dropped"""
    idx = sorted(idx, key=lambda i: len(rows[i]["text"]))
    for k in range(0, len(idx), bs):
        b = idx[k : k + bs]
        enc = tok(
            [rows[i]["text"] for i in b],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=maxlen,
            return_offsets_mapping=True,
        )
        offs = enc.pop("offset_mapping")
        enc = {x: v.to(dev) for x, v in enc.items()}
        h = lm(**enc, output_hidden_states=True).hidden_states[LAYER]
        m = enc["attention_mask"].bool()
        for j, i in enumerate(b):
            pos = torch.where(m[j])[0][1:]
            fn(i, enc["input_ids"][j, pos].tolist(), offs[j, pos.cpu()].tolist(), h[j, pos].float())


class SAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        W = torch.randn(NF, D)
        W = W / W.norm(dim=1, keepdim=True)
        self.W_dec = torch.nn.Parameter(W.clone())
        self.W_enc = torch.nn.Parameter(W.T.clone())
        self.b_enc = torch.nn.Parameter(torch.zeros(NF))
        self.b_dec = torch.nn.Parameter(torch.zeros(D))

    def encode(self, x):
        pre = torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        v, i = pre.topk(K, dim=-1)
        return v, i

    def decode(self, v, i):
        return (v.unsqueeze(-1) * self.W_dec[i]).sum(-2) + self.b_dec


if stage == "extract":
    tok, lm = load_lm()
    tr = [i for i, r in enumerate(rows) if r["split"] == "train"]
    ess = [i for i in tr if rows[i]["register"] == "essay"]
    zh = [i for i in tr if rows[i]["register"] == "zhihu"]
    random.Random(0).shuffle(zh)
    est = lambda i: len(rows[i]["text"]) * 0.75  # ~tokens per char for this text
    budget, pick = MAX_TOKENS - sum(est(i) for i in ess), list(ess)
    for i in zh:
        if budget <= 0:
            break
        pick.append(i)
        budget -= est(i)
    A = np.lib.format.open_memmap(f"{OUT}/acts.npy", mode="w+", dtype=np.float16, shape=(int(MAX_TOKENS * 1.3), D))
    n = [0]
    t0 = time.time()

    def keep(i, ids, offs, h):
        m = min(len(ids), A.shape[0] - n[0])
        A[n[0] : n[0] + m] = h[:m].half().cpu().numpy()
        n[0] += m

    run_texts(tok, lm, pick, keep)
    json.dump({"tokens": n[0], "texts": len(pick), "essay_texts": len(ess)}, open(f"{OUT}/acts_meta.json", "w"))
    print(f"extracted {n[0]} tokens from {len(pick)} texts in {time.time() - t0:.0f}s", flush=True)

elif stage == "train":
    N = json.load(open(f"{OUT}/acts_meta.json"))["tokens"]
    A = torch.from_numpy(np.load(f"{OUT}/acts.npy", mmap_mode="r")[:N].astype(np.float16))  # in RAM, ~15 GB
    smp = A[torch.randint(0, N, (200000,))].float()
    mu = smp.mean(0)
    s = (smp - mu).norm(dim=1).mean()
    sae = SAE().to(dev)
    opt = torch.optim.Adam(sae.parameters(), lr=float(os.environ.get("LR", 2e-4)), betas=(0.9, 0.999))
    mu_d, s_d = mu.to(dev), s.to(dev)
    fired = torch.zeros(NF, device=dev)
    t0 = time.time()
    for step in range(STEPS):
        x = (A[torch.randint(0, N, (BS,))].to(dev).float() - mu_d) / s_d
        v, i = sae.encode(x)
        xh = sae.decode(v, i)
        loss = ((xh - x) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            sae.W_dec.data /= sae.W_dec.data.norm(dim=1, keepdim=True)
            fired[i[v > 0]] = 1
        if step % 500 == 0 or step == STEPS - 1:
            fvu = (((xh - x) ** 2).sum(-1).mean() / ((x - x.mean(0)) ** 2).sum(-1).mean()).item()
            print(
                f"step {step} loss {loss.item():.4f} fvu {fvu:.4f} features fired so far {int(fired.sum())} "
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
            if step % 2000 == 0:
                fired.zero_()
    torch.save({"state": sae.state_dict(), "mu": mu, "s": s, "layer": LAYER, "k": K}, f"{OUT}/sae.pt")
    print("saved", flush=True)

elif stage == "analyze":
    ck = torch.load(f"{OUT}/sae.pt")
    sae = SAE().to(dev)
    sae.load_state_dict(ck["state"])
    mu, s = ck["mu"].to(dev), ck["s"].to(dev)
    P = np.load(probes)
    w = torch.tensor(P[f"w{LAYER}"], device=dev, dtype=torch.float32)
    b0 = float(P[f"b{LAYER}"])
    contrib_w = s * (sae.W_dec.detach() @ w)  # score added per unit of feature activation
    tok, lm = load_lm()
    idx = [i for i, r in enumerate(rows) if r["split"] in ("test", "extra")]
    groups = {}  # (gen, register) -> per-feature counters
    store = {}  # row -> (ids, offs, top idx [T,K] int16, values [T,K] fp16)
    stats = {"orig": [], "recon": [], "fvu_num": 0.0, "fvu_den": 0.0}

    def feed(i, ids, offs, h):
        x = (h - mu) / s
        with torch.no_grad():
            v, ix = sae.encode(x)
            xh = sae.decode(v, ix)
        stats["fvu_num"] += float(((xh - x) ** 2).sum())
        stats["fvu_den"] += float(((x - x.mean(0)) ** 2).sum())
        stats["orig"].append((i, float((h @ w).mean() + b0), float(((xh * s + mu) @ w).mean() + b0)))
        key = (rows[i]["gen"], rows[i]["register"])
        g = groups.setdefault(
            key,
            {
                "tok": 0,
                "texts": 0,
                "fire": torch.zeros(NF, device=dev),
                "act": torch.zeros(NF, device=dev),
                "score": torch.zeros(NF, device=dev),
                "textfire": torch.zeros(NF, device=dev),
            },
        )
        T = len(ids)
        on = torch.zeros(T, NF, device=dev)
        on.scatter_(1, ix, v)
        g["tok"] += T
        g["texts"] += 1
        g["fire"] += (on > 0).float().sum(0)
        g["act"] += on.sum(0)
        g["score"] += on.mean(0) * contrib_w  # this text's score from each feature (text score = mean over tokens)
        g["textfire"] += ((on > 0).any(0)).float()
        store[i] = (ids, offs, ix.cpu().numpy().astype(np.int16), v.half().cpu().numpy())

    run_texts(tok, lm, idx, feed)
    res = {"layer": LAYER, "nf": NF, "k": K, "fvu": round(stats["fvu_num"] / stats["fvu_den"], 4)}
    o = np.array(stats["orig"])
    gen = np.array([rows[int(i)]["gen"] for i in o[:, 0]])

    def auc(pos, neg):
        sc = np.concatenate([pos, neg])
        r = sc.argsort().argsort() + 1.0
        return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

    res["probe_auc_orig"] = round(auc(o[gen == "human", 1], o[gen == "deepseek", 1]), 4)
    res["probe_auc_recon"] = round(auc(o[gen == "human", 2], o[gen == "deepseek", 2]), 4)
    res["probe_score_corr_orig_recon"] = round(float(np.corrcoef(o[:, 1], o[:, 2])[0, 1]), 4)

    def rate(key):
        g = groups[key]
        return (g["fire"] / g["tok"]).cpu().numpy()

    H = {r_: rate(("human", r_)) for r_ in ("essay", "zhihu")}
    Dp = {r_: rate(("deepseek", r_)) for r_ in ("essay", "zhihu")}
    Hk = rate(("haiku", "essay"))
    sc_h = sum(groups[("human", r_)]["score"] for r_ in ("essay", "zhihu")) / sum(
        groups[("human", r_)]["texts"] for r_ in ("essay", "zhihu")
    )
    sc_d = sum(groups[("deepseek", r_)]["score"] for r_ in ("essay", "zhihu")) / sum(
        groups[("deepseek", r_)]["texts"] for r_ in ("essay", "zhihu")
    )
    gap_f = (sc_h - sc_d).cpu().numpy()
    gap_total = float(o[gen == "human", 1].mean() - o[gen == "deepseek", 1].mean())
    res["gap_total"] = round(gap_total, 3)
    order = np.argsort(-np.abs(gap_f))
    res["gap_share_top"] = {n: round(float(gap_f[order[:n]].sum() / gap_total), 3) for n in (10, 50, 200, 1000)}
    eps = 1e-5
    lr_all = np.log((H["essay"] + H["zhihu"] + eps) / (Dp["essay"] + Dp["zhihu"] + eps))
    support = np.minimum(H["essay"] + H["zhihu"], Dp["essay"] + Dp["zhihu"]) + np.maximum(
        H["essay"] + H["zhihu"], Dp["essay"] + Dp["zhihu"]
    )

    def contexts(f, gens, n=20):
        """strongest firings of feature f in texts of gens: (activation, text snippet with the token in 【】)"""
        hits = []
        for i, (ids, offs, ix, v) in store.items():
            if rows[i]["gen"] not in gens:
                continue
            t_, kk = np.where(ix == f)
            for t, k_ in zip(t_, kk):
                hits.append((float(v[t, k_]), i, t))
        hits.sort(reverse=True)
        out, seen = [], set()
        for a, i, t in hits:
            if (i, t // 8) in seen:
                continue
            seen.add((i, t // 8))
            text = rows[i]["text"]
            st, en = store[i][1][t]
            out.append(
                [
                    round(a, 2),
                    rows[i]["gen"],
                    rows[i]["register"],
                    text[max(0, st - 30) : st] + "【" + text[st:en] + "】" + text[en : en + 20],
                ]
            )
            if len(out) >= n:
                break
        return out

    def describe(f):
        return {
            "feature": int(f),
            "rate_per_1k": {
                "human_essay": round(1000 * float(H["essay"][f]), 2),
                "human_zhihu": round(1000 * float(H["zhihu"][f]), 2),
                "deepseek_essay": round(1000 * float(Dp["essay"][f]), 2),
                "deepseek_zhihu": round(1000 * float(Dp["zhihu"][f]), 2),
                "haiku_essay": round(1000 * float(Hk[f]), 2),
            },
            "log_ratio_human_over_deepseek": round(float(lr_all[f]), 2),
            "gap_contribution": round(float(gap_f[f]), 3),
            "probe_weight_per_unit": round(float(contrib_w[f]), 3),
        }

    ok = support > 2e-3  # fires on at least ~1 token in 1000 on one side
    top_d = [f for f in np.argsort(lr_all) if ok[f]][:40]
    top_h = [f for f in np.argsort(-lr_all) if ok[f]][:40]
    top_gap = list(order[:40])
    res["deepseek_skewed"] = [describe(f) | {"contexts": contexts(f, ("deepseek", "haiku"))} for f in top_d]
    res["human_skewed"] = [describe(f) | {"contexts": contexts(f, ("human",))} for f in top_h]
    res["largest_gap_contribution"] = [
        describe(f)
        | {"contexts_deepseek": contexts(f, ("deepseek",), 10), "contexts_human": contexts(f, ("human",), 10)}
        for f in top_gap
    ]
    res["dead_or_rare"] = int(((H["essay"] + H["zhihu"] + Dp["essay"] + Dp["zhihu"]) == 0).sum())
    res["all_rates_per_1k"] = {
        k: [round(1000 * float(x), 3) for x in v]
        for k, v in (
            ("human_essay", H["essay"]),
            ("human_zhihu", H["zhihu"]),
            ("deepseek_essay", Dp["essay"]),
            ("deepseek_zhihu", Dp["zhihu"]),
            ("haiku_essay", Hk),
        )
    }
    res["all_gap_contribution"] = [round(float(x), 4) for x in gap_f]
    json.dump(res, open(f"{OUT}/features.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}), flush=True)
    print("done", flush=True)
