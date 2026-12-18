"""Style reward (user decisions 2026-12-06): layer-24 probe score with the user's 无所谓 human-side groups not rewarded,
capped at the human median per register, plus an explicit penalty for the 7 regex-detectable 该改 habits when one repeats.

build: reproduce the layer-24 clause clustering of probe.py (run1, export.json), match the clusters to the saved
       patterns_L24.json groups, save human-side centroids + member-similarity thresholds + per-register caps.
score: score a JSON list of {"register", "text", ...}; writes the same list with a "reward" dict added.
  per text: raw = mean token score s_t = h_t.w + b (> 0 human-ward); style = same mean with tokens of noise clauses left
  out (a clause is noise if it is human-ward, its nearest human-side centroid is a 无所谓 group, and the similarity is
  above that group's 10th-percentile member similarity); capped = min(style, cap[register]);
  habits = counts of the 7 regexes; repeats = sum(max(0, count - 1)).
usage (box): venv/bin/python reward.py build export.json run1 out_dir
             venv/bin/python reward.py score out_dir in.json out.json
"""

import json
import os
import re
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
MAXLEN, BS, L = int(os.environ.get("MAXLEN", 1024)), int(os.environ.get("BS", 8)), 24
NOISE = [2, 3, 10, 11]  # human_ward groups marked 无所谓 (workbench pattern_marks)
CL = re.compile(r"[^，。！？；：、…—!?;:]+[，。！？；：、…—!?;:”」』]*")
HABITS = {  # the 7 regex-detectable 该改 groups (deepseek_ward 1, 3, 4, 5, 6, 7, 8)
    "这话听着X": r"这(句)?话听着",
    "X这东西/这件事，": r"(这件事|这东西|这地方|这事儿?)[，,]",
    "X放在一起，": r"((放|摆|拼)(在)?一(起|块儿?)(看)?|拼起来)[，,]",
    "不是X，": r"(^|[，。；！？“])(这)?不是[^，。；！？]{1,8}[，。；]",
    "这段话我读了几遍": r"(这句话|这话|这段话|这四个字)[^。！？]{0,6}(记了|读了|读过|抄|信)",
    "别把X当Y": r"别(把|光|用|急着)",
    "钱不多，": r"(^|[，。；！？“])[^，。；！？不]{1,3}不算?(多|少|大|小|高|低|贵|长|短|快|慢|重|难|远)[，,]",
}

stage = sys.argv[1]
dev = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
model.layers = model.layers[: L + 1]  # hidden_states[L] = output of layer L, before the final norm
model = model.to(dev).eval()


@torch.no_grad()
def forward(texts):
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN, return_offsets_mapping=True)
    offs = enc.pop("offset_mapping")
    enc = {k: v.to(dev) for k, v in enc.items()}
    H = model(**enc, output_hidden_states=True).hidden_states[L].float()
    mask = enc["attention_mask"].clone()
    mask[torch.arange(len(texts)), mask.float().argmax(1)] = 0  # first real token excluded, as in probe.py
    return H, mask.cpu().numpy(), offs


def clauses_of(text, H_k, mk, offs_k, st_k):
    """yield (clause, token positions, clause score, clause vec minus text mean) for clauses with >= 3 tokens"""
    pos = [p for p in range(H_k.shape[0]) if mk[p]]
    o = np.array([int(offs_k[p, 0]) for p in pos])
    hm = H_k[pos].mean(0)
    for mt in CL.finditer(text):
        sel = [pos[j] for j in np.where((o >= mt.start()) & (o < mt.end()))[0]]
        if len(sel) >= 3:
            yield mt.group(), sel, float(st_k[sel].mean()), H_k[sel].mean(0) - hm


def batches(n, key):
    idx = sorted(range(n), key=key)
    for k in range(0, n, BS):
        yield idx[k : k + BS]


if stage == "build":
    rows = json.load(open(sys.argv[2], encoding="utf-8"))
    run, out = sys.argv[3], sys.argv[4]
    os.makedirs(out, exist_ok=True)
    z = np.load(f"{run}/probes.npz")
    w, b0 = torch.tensor(z[f"w{L}"], device=dev, dtype=torch.float32), float(z[f"b{L}"])
    saved = json.load(open(f"{run}/patterns_L{L}.json", encoding="utf-8"))["human_ward"]
    idx = [i for i, r in enumerate(rows) if r["split"] in ("test", "extra")]
    recs, vecs, text_scores = [], [], []
    for bt in batches(len(idx), lambda j: len(rows[idx[j]]["text"])):
        ids = [idx[j] for j in bt]
        H, mk, offs = forward([rows[i]["text"] for i in ids])
        st = H @ w + b0
        for k, i in enumerate(ids):
            m = mk[k].astype(bool)
            text_scores.append(
                (
                    rows[i]["gen"],
                    rows[i]["register"],
                    rows[i]["split"],
                    float(st[k][torch.tensor(m, device=dev)].mean()),
                )
            )
            for c, sel, s, v in clauses_of(rows[i]["text"], H[k], mk[k], offs[k], st[k]):
                recs.append((i, c, s))
                vecs.append(v.half().cpu())
    V = torch.stack(vecs).float().to(dev)
    sc = np.array([r[2] for r in recs])
    g_ = np.array([rows[r[0]]["gen"] for r in recs])
    tail = sc >= np.quantile(sc[g_ == "human"], 0.95)
    msel = np.where((g_ == "human") & tail)[0]
    # k-means as probe.py (K=12), but started from the saved groups: each centroid = mean of its saved example clauses
    # (random init did not reproduce the groups on a different GPU)
    Z = torch.nn.functional.normalize(V[msel], dim=1)
    txt = np.array([recs[x][1] for x in msel])
    C = torch.nn.functional.normalize(
        torch.stack(
            [
                Z[torch.tensor(np.isin(txt, list(set(g["central"]) | set(g["random"]))), device=dev)].mean(0)
                for g in saved
            ]
        ),
        dim=1,
    )
    for _ in range(int(os.environ.get("KM_IT", 50))):
        a = (Z @ C.T).argmax(1)
        C = torch.nn.functional.normalize(
            torch.stack([Z[a == j].mean(0) if (a == j).any() else C[j] for j in range(12)]), dim=1
        )
    sim = (Z @ C.T).cpu().numpy()
    a = sim.argmax(1)
    # match new clusters to saved groups by overlap of member clause texts with the saved central+random lists
    texts_of = [set(recs[msel[x]][1] for x in np.where(a == j)[0]) for j in range(12)]
    match, report = {}, []
    for gi, g in enumerate(saved):
        ref = set(g["central"]) | set(g["random"])
        ov = [len(ref & texts_of[j]) / len(ref) for j in range(12)]
        j = int(np.argmax(ov))
        match[gi] = j
        report.append(
            {
                "group": gi,
                "cluster": j,
                "overlap": round(ov[j], 2),
                "size_saved": g["size"],
                "size_new": int((a == j).sum()),
            }
        )
    for x in report:
        print(json.dumps(x), flush=True)
    if len(set(match.values())) != 12:
        print("WARNING: groups did not match one-to-one", flush=True)
    cent = np.stack([C[match[gi]].cpu().numpy() for gi in range(12)])
    thr = np.array([float(np.quantile(sim[a == match[gi], match[gi]], 0.10)) for gi in range(12)])
    ts = np.array([t[3] for t in text_scores])
    gen_t, reg_t, spl_t = (np.array([t[j] for t in text_scores]) for j in range(3))
    np.savez(f"{out}/reward_model.npz", w=z[f"w{L}"], b=np.array(b0), cent=cent, thr=thr, noise=np.array(NOISE))
    json.dump(
        {"match": report, "thr": thr.round(4).tolist()}, open(f"{out}/build.json", "w"), ensure_ascii=False, indent=1
    )
    np.save(f"{out}/test_text_scores_raw.npy", ts)
    json.dump(
        [{"gen": t[0], "register": t[1], "split": t[2]} for t in text_scores], open(f"{out}/test_text_meta.json", "w")
    )
    print("built", flush=True)

elif stage == "score":
    out, fin, fout = sys.argv[2], sys.argv[3], sys.argv[4]
    z = np.load(f"{out}/reward_model.npz")
    w, b0 = torch.tensor(z["w"], device=dev, dtype=torch.float32), float(z["b"])
    cent = torch.tensor(z["cent"], device=dev)
    thr, noise = z["thr"], set(z["noise"].tolist())
    capf = f"{out}/caps.json"
    caps = json.load(open(capf)) if os.path.exists(capf) else None
    rows = json.load(open(fin, encoding="utf-8"))
    for bt in batches(len(rows), lambda i: len(rows[i]["text"])):
        H, mk, offs = forward([rows[i]["text"] for i in bt])
        st = H @ w + b0
        for k, i in enumerate(bt):
            t = rows[i]["text"]
            keep = mk[k].astype(bool).copy()
            raw = float(st[k][torch.tensor(keep, device=dev)].mean())
            n_cl, n_noise, cl = 0, 0, []
            for c, sel, s, v in clauses_of(t, H[k], mk[k], offs[k], st[k]):
                n_cl += 1
                cl.append([c, round(s, 2)])
                cs = (torch.nn.functional.normalize(v, dim=0) @ cent.T).cpu().numpy()
                g = int(cs.argmax())
                if s > 0 and g in noise and cs[g] >= thr[g]:
                    n_noise += 1
                    keep[sel] = False
            style = float(st[k][torch.tensor(keep, device=dev)].mean()) if keep.any() else 0.0
            hab = {n: len(re.findall(p, t)) for n, p in HABITS.items()}
            r = {
                "raw": round(raw, 3),
                "style": round(style, 3),
                "clauses": n_cl,
                "noise_clauses": n_noise,
                "habits": {n: c for n, c in hab.items() if c},
                "repeats": sum(max(0, c - 1) for c in hab.values()),
                "chars": len(t),
            }
            if os.environ.get("DUMP_CLAUSES"):
                r["clause_scores"] = cl
            if caps:
                r["capped"] = round(min(style, caps[rows[i]["register"]]), 3)
            rows[i]["reward"] = r
    json.dump(rows, open(fout, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("scored", len(rows), flush=True)
