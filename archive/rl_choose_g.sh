#!/bin/bash
# Overnight (2026-12-15): wait for the small reward tests, choose A20 or D20 by the pre-registered rule, seed line G round 1 with the
# chosen test model, and start scripts/rl_loop_g.sh from round 2. Runs on the box.
# Rule: D20 if it is not really worse than SFT on anything (95 % range upper end >= 0 for human, meaning, grammar/word; lower end <= 0
# for copy) and its human-likeness estimate beats A20's; otherwise A20 (A20 met the rule: human +0.02, meaning +0.007, gw +0.12, copy -0.010).
cd /root/work/hz
L=data/rl/G; F=data/rl/F; B=/root/work/rl; mkdir -p $L
log() { echo "$(date +%H:%M) $*" >> $L/status.txt; }
until grep -q "ALL TESTS DONE" $F/status.txt; do sleep 60; done
opt=$(python3 - <<'E'
import json, random, statistics as st, os
from collections import defaultdict
def cp(t, s, n=4):
    a = {t[i:i + n] for i in range(len(t) - n + 1)}; b = {s[i:i + n] for i in range(len(s) - n + 1)}
    return len(a & b) / max(1, len(a))
def ci(o):
    d = f"data/rl/F/t{o}/eval"
    if not os.path.exists(f"{d}/chk.jsonl"):
        return None
    H = {json.loads(l)["id"]: json.loads(l) for l in open(f"{d}/hum.jsonl")}
    C = {json.loads(l)["id"]: json.loads(l) for l in open(f"{d}/chk.jsonl")}
    ev = {x["id"]: x for x in json.load(open(f"{d}/ev_in.json"))}
    by = defaultdict(lambda: defaultdict(list))
    for i in H:
        if i in C:
            by[i.split("|")[0]][i.split("|")[1][0]].append((H[i]["h"], C[i]["m"], C[i]["gw"], cp(ev[i]["new"], ev[i]["orig"])))
    ks = [k for k in by if by[k]["S"] and by[k]["M"]]; rng = random.Random(0); out = []
    for j in range(4):
        g = sorted(st.mean(x[j] for k in kk for x in by[k]["M"]) - st.mean(x[j] for k in kk for x in by[k]["S"])
                   for kk in ([rng.choice(ks) for _ in ks] for _ in range(4000)))
        out.append((st.mean(g), g[100], g[3900]))
    return out
a, d = ci("A20"), ci("D20")
ok = lambda c: c and c[0][2] >= 0 and c[1][2] >= 0 and c[2][2] >= 0 and c[3][1] <= 0
fmt = lambda c: " ".join(f"{n} {m:+.3f} ({lo:+.3f}..{hi:+.3f})" for n, (m, lo, hi) in zip(("human", "meaning", "gw", "copy"), c)) if c else "missing"
pick = "D20" if ok(d) and d[0][0] > a[0][0] else "A20"
print(pick, "| A20:", fmt(a), "| D20:", fmt(d), "| D20 meets rule:", bool(ok(d)))
E
)
log "choice: $opt"
o=${opt%% *}
case $o in D20) HW=2 ;; *) HW=1 ;; esac
mkdir -p $L/r1 && cp $F/t$o/{samples.json,abs_in.json,hum.jsonl,chk.jsonl,grpo_rows.jsonl} $L/r1/
rm -rf $B/rl_g1 && cp -r $B/rl_t$o $B/rl_g1 && rm -rf $B/rl_tA20 $B/rl_tD20 $B/rl_f1
log "G: round 1 = test model $o (HW=$HW COPYW=20 DECOPY=0); starting rounds 2.. (no new round after 08:00)"
HW=$HW COPYW=20 DECOPY=0 bash scripts/rl_loop_g.sh 2 20
