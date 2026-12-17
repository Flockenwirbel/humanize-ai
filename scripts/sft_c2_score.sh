#!/bin/bash
# 2026-12-15 C2 ep6 (chosen by the pre-registered rule: longest and least anchored on eval30) vs s4r7m6, same run.
# Same scoring as sft_clean_eval.sh: side-by-side 8+8 passes, single-text Sol x 2 for both. Runs ON paratera 1.
cd /root/work/hz
export ROOT=/root/work/hz CODEX_MODEL=gpt-6.2-sol SOL_BACKEND=api
EP=${EP:-6}  # EP=4: 2026-12-15 user chose C2 ep4 as the candidate start (between s4r7m6 and the error-prone ep6)
L=data/rl/C2e$EP; W=25; E=$L/eval
[ -n "$ARM" ] && L=data/arms/$ARM && E=$L/eval  # 2026-12-15 proposal arms (draft, humanizer): GEN = their gen.json, scored the same way
mkdir -p $L; rm -rf $E; mkdir -p $E/pass
log() { echo "$(date +%H:%M) $*" >> $L/status.txt; }
cp ${GEN:-/root/work/rl/ev_c2_ep$EP.json} $E/gen.json || { log "C2: FAILED no generation"; exit 1; }
python3 scripts/rl_list.py evalin $E > /dev/null
python3 - $E <<'P'
import json, sys
e = sys.argv[1]
ev = json.load(open(f"{e}/ev_in.json", encoding="utf-8"))
s = [{"id": "t07|" + x["id"].split("|")[0] + "|" + x["id"].split("|")[1][1:], "register": x["register"], "text": x["new"]}
     for x in ev if x["id"].split("|")[1][0] == "S"]
json.dump(s, open(f"{e}/s.json", "w", encoding="utf-8"), ensure_ascii=False)
P
log "C2: scoring ep$EP (API, reasoned answers only)"
for sweep in 1 2; do
  for r in 0 1 2 3 4 5 6 7; do
    SEED=601 ROT=$r WORKERS=$W python3 scripts/sol_list.py $E/ev_in.json $E/pass/h_$r.jsonl >> $L/sol.log 2>&1 &
    LIST_PROMPT=check SEED=601 ROT=$r WORKERS=$W python3 scripts/sol_list.py $E/ev_in.json $E/pass/c_$r.jsonl >> $L/sol.log 2>&1 &
  done
  for p in 1 2; do
    WORKERS=30 python3 scripts/codex_absolute.py $E/a.json $E/abs$p.jsonl >> $L/sol.log 2>&1 &
    WORKERS=30 python3 scripts/codex_absolute.py $E/s.json $E/abs_s$p.jsonl >> $L/sol.log 2>&1 &
  done
  wait
done
python3 scripts/rl_list.py agg $E/hum.jsonl human $E/pass/h_{0..7}.jsonl >> $L/sol.log
python3 scripts/rl_list.py agg $E/chk.jsonl check $E/pass/c_{0..7}.jsonl >> $L/sol.log
python3 scripts/rl_list.py evalstats $E ${ARM:-C2e$EP} $L/curve.jsonl >> $L/status.txt
log "C2: DONE"
