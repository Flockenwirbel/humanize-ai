#!/bin/bash
# Line H (2026-12-15, user: "penalise all errors heavily and retry" + "penalise copying, errors, meaning-loss, every anti-human-likeness"):
# wait for the small tests P1 (HW 2, EW 3, COPYW 50, MW 10) and P2 (HW 3, EW 4, COPYW 70, MW 12), choose, seed round 1, run rl_loop_h.sh 2..10.
# Rule: an option qualifies if it is not really worse than SFT on anything (95 % range upper end >= 0 for human, meaning,
# grammar/word; lower end <= 0 for copy); among qualifying options more real improvements wins (tie: larger human gain); none -> no run.
cd /root/work/hz
L=data/rl/H; F=data/rl/F; B=/root/work/rl; mkdir -p $L
log() { echo "$(date +%H:%M) $*" >> $L/status.txt; }
n0=$(grep -c "ALL TESTS DONE" $F/status.txt)
until [ "$(grep -c "ALL TESTS DONE" $F/status.txt)" -gt "$n0" ]; do sleep 60; done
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
R = {o: ci(o) for o in ("P1", "P2")}
ok = lambda c: bool(c) and c[0][2] >= 0 and c[1][2] >= 0 and c[2][2] >= 0 and c[3][1] <= 0
fmt = lambda c: " ".join(f"{n} {m:+.3f} ({lo:+.3f}..{hi:+.3f})" for n, (m, lo, hi) in zip(("human", "meaning", "gw", "copy"), c)) if c else "missing"
q = [o for o in R if ok(R[o])]
better = lambda c: (c[0][1] > 0) + (c[1][1] > 0) + (c[2][1] > 0) + (c[3][2] < 0)
pick = max(q, key=lambda o: (better(R[o]), R[o][0][0])) if q else "none"
print(pick, " | ".join(f"{o}: {fmt(R[o])} qualifies {ok(R[o])}" for o in R))
E
)
log "choice: $opt"
o=${opt%% *}
[ "$o" = none ] && { log "STOP: no option qualifies; no line H run"; exit 0; }
case $o in P1) HW=2; EW=3; CW=50; MW=10 ;; P2) HW=3; EW=4; CW=70; MW=12 ;; esac
mkdir -p $L/r1 && cp $F/t$o/{samples.json,abs_in.json,hum.jsonl,chk.jsonl,grpo_rows.jsonl} $L/r1/
rm -rf $B/rl_h1 && mv $B/rl_t$o $B/rl_h1 && rm -rf $B/rl_tP1 $B/rl_tP2
log "H: round 1 = test model $o (HW=$HW EW=$EW COPYW=$CW MW=$MW DECOPY=0); starting rounds 2..10, teacher-guided (Gemini rewrite in each group, human passes 7)"
TEACHER=data/rl/teacher.json HP=7 HW=$HW EW=$EW COPYW=$CW MW=$MW DECOPY=0 bash scripts/rl_loop_h.sh 2 10
