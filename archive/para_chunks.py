"""Sentence-aligned chunks of content-fixed pairs (DeepSeek paraphrase -> human original) for the "de-polish" writer, and
chunking / stitching of texts to rewrite. Same norm / sentence split / alignment as smell_locate.py.
usage:
  uv run python scripts/para_chunks.py train pairs.json train.jsonl val.jsonl   (pairs: locate_pairs.json "train")
  uv run python scripts/para_chunks.py split texts.json chunks.json            (texts: [{source_id, register, text}])
  uv run python scripts/para_chunks.py stitch chunks_out.json texts_out.json   (writer_gen output on chunks, sample 0..N-1)
env: MAXC 260 (max DeepSeek-side chars per chunk), VAL 0.1
"""

import difflib
import json
import os
import random
import re
import sys

MAXC = int(os.environ.get("MAXC", 260))


def norm(t):
    t = re.sub(r"\*\*|^#+\s*|^>\s*|^[-*]\s+|^\d+[.、]\s*", "", t, flags=re.M)
    t = re.sub(r"([。！？!?…”」）)：:；;，,、])\s*\n+\s*", r"\1", t)
    t = re.sub(r"\s*\n+\s*", "。", t)
    return re.sub(r"(?<=[一-鿿，。！？；：“”])\s+|\s+(?=[一-鿿，。！？；：“”])", "", t).strip()


def sents(t):
    return [s for s in re.findall(r"[^。！？!?…]*[。！？!?…]+[”」』）)]*|[^。！？!?…]+$", t) if s.strip()]


def align(H, A):
    sim = lambda x, y: difflib.SequenceMatcher(None, x, y, autojunk=False).ratio()  # noqa: E731
    n, m = len(H), len(A)
    best = {(0, 0): 0.0}
    back = {}
    for i in range(n + 1):
        for j in range(m + 1):
            if (i, j) not in best:
                continue
            for di, dj in ((1, 1), (1, 2), (2, 1), (1, 0), (0, 1)):
                if i + di > n or j + dj > m:
                    continue
                v = best[(i, j)] + (sim("".join(H[i : i + di]), "".join(A[j : j + dj])) if di and dj else -0.3)
                if v > best.get((i + di, j + dj), -1e9):
                    best[(i + di, j + dj)] = v
                    back[(i + di, j + dj)] = (i, j)
    g, cur = [], (n, m)
    while cur != (0, 0):
        pi, pj = back[cur]
        g.append((pi, cur[0], pj, cur[1]))
        cur = (pi, pj)
    return g[::-1]


def windows(lengths, offset=0):
    """consecutive index ranges with summed length <= MAXC (at least one item)"""
    out, start, tot = [], 0, 0
    if offset:
        out.append((0, offset))
        start = offset
    for i in range(start, len(lengths)):
        if i > start and tot + lengths[i] > MAXC:
            out.append((start, i))
            start, tot = i, 0
        tot += lengths[i]
    if start < len(lengths):
        out.append((start, len(lengths)))
    return out


mode = sys.argv[1]
if mode == "train":
    P = json.load(open(sys.argv[2], encoding="utf-8"))["train"]
    rng = random.Random(0)
    rng.shuffle(P)
    nval = max(1, int(len(P) * float(os.environ.get("VAL", 0.1))))
    reg = lambda sid: "zhihu" if sid.startswith("zhihu") else "essay"  # noqa: E731
    for split, part, path in (("val", P[:nval], sys.argv[4]), ("train", P[nval:], sys.argv[3])):
        rows = []
        for p in part:
            H, A = sents(norm(p["human"])), sents(norm(p["ai"]))
            G = [g for g in align(H, A)]
            L = [len("".join(A[g[2] : g[3]])) for g in G]
            for off in (0, 2) if split == "train" else (0,):
                for a, b in windows(L, off):
                    src = "".join("".join(A[g[2] : g[3]]) for g in G[a:b])
                    tgt = "".join("".join(H[g[0] : g[1]]) for g in G[a:b])
                    if src and tgt:
                        rows.append(
                            {"source_id": p["source_id"], "register": reg(p["source_id"]), "input": src, "target": tgt}
                        )
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(split, len(part), "pairs", len(rows), "chunks")
elif mode == "split":
    T = json.load(open(sys.argv[2], encoding="utf-8"))
    out = []
    for t in T:
        S = sents(norm(t["text"]))
        for k, (a, b) in enumerate(windows([len(s) for s in S])):
            out.append({"source_id": f"{t['source_id']}@@{k}", "register": t["register"], "text": "".join(S[a:b])})
    json.dump(out, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False)
    print(len(T), "texts", len(out), "chunks")
elif mode == "stitch":
    C = json.load(open(sys.argv[2], encoding="utf-8"))
    by = {}
    for c in C:
        sid, k = c["source_id"].rsplit("@@", 1)
        by.setdefault((sid, c["sample"], c["arm"], c["register"]), []).append((int(k), c["text"]))
    out = [
        {
            "arm": arm,
            "sample": s,
            "source_id": sid,
            "register": rg,
            "text": "".join(t for _, t in sorted(v)),
            "finish": "stop",
        }
        for (sid, s, arm, rg), v in by.items()
    ]
    json.dump(out, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False)
    print(len(out), "texts")
