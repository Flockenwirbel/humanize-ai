"""Best-of-N selection for rejection-sampling fine-tuning.

For each draft, among its scored samples keep those that pass the gates (finish == stop; length 0.75-1.25 of the draft;
no repeated 该改 habit), rank by capped style, and keep the best one if it beats the draft's own style.
usage: python3 scripts/rft_select.py drafts.json scored_drafts.json scored_samples.json caps.json out.jsonl
  drafts.json: [{source_id, register, text}]; scored_drafts.json: the same drafts scored by reward.py
"""

import json
import sys

drafts = {r["source_id"]: r for r in json.load(open(sys.argv[1], encoding="utf-8"))}
dsc = {r["source_id"]: r["reward"] for r in json.load(open(sys.argv[2], encoding="utf-8"))}
samples = json.load(open(sys.argv[3], encoding="utf-8"))
caps = json.load(open(sys.argv[4]))
best, stats = {}, {"samples": len(samples), "gate_finish": 0, "gate_length": 0, "gate_habit": 0}
for r in samples:
    s, w = r["source_id"], r["reward"]
    if r.get("finish") != "stop":
        stats["gate_finish"] += 1
        continue
    if not 0.75 <= w["chars"] / dsc[s]["chars"] <= 1.25:
        stats["gate_length"] += 1
        continue
    if w["repeats"] > 0:
        stats["gate_habit"] += 1
        continue
    v = min(w["style"], caps[r["register"]])
    if s not in best or v > best[s][0]:
        best[s] = (v, r)
kept = [(s, v, r) for s, (v, r) in best.items() if v > dsc[s]["style"]]
with open(sys.argv[5], "w", encoding="utf-8") as fo:
    for s, v, r in kept:
        fo.write(
            json.dumps(
                {
                    "source_id": s,
                    "register": r["register"],
                    "input": drafts[s]["text"],
                    "target": r["text"],
                    "style": v,
                    "draft_style": dsc[s]["style"],
                },
                ensure_ascii=False,
            )
            + "\n"
        )
gain = [v - dsc[s]["style"] for s, v, _ in kept]
stats |= {
    "drafts": len(drafts),
    "with_valid": len(best),
    "kept": len(kept),
    "mean_gain_kept": round(sum(gain) / max(1, len(gain)), 2),
}
print(json.dumps(stats))
