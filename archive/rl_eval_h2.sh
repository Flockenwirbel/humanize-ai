#!/bin/bash
# 2026-12-15 eval only of the first teacher-guided model rl_h2 (user: "use API only"). Clean regeneration (an earlier run had two
# generators on the same comb dir), side-by-side 8+8 passes, single-text Sol x 2 for the policy AND the SFT rewrites in the same run
# (findings §28; sol_call rejects answers without reasoning).
cd /root/work/hz
export ROOT=/root/work/hz CODEX_MODEL=gpt-6.2-sol SOL_BACKEND=api
L=data/rl/H; B=/root/work/rl; W=25
log() { echo "$(date +%H:%M) $*" >> $L/status.txt; }
cat > $B/gen_he2.sh <<EOF
source /root/work/venv2/bin/activate
cd $B
rm -rf comb && python dpo_train.py --combine s4r7m6_ep3 rl_h2 comb > comb_he2.log 2>&1
N=4 TEMP=0.7 python writer_gen.py eval30.json eval_he2.json evhe2 comb > geneval_he2.log 2>&1
touch gen_he2.done
EOF
rm -f $B/gen_he2.done $B/eval_he2.json; (setsid nohup bash $B/gen_he2.sh < /dev/null > /dev/null 2>&1 &)
log "eval h2: regenerating cleanly (SFT + rl_h2, eval30 x 4)"
until [ -f $B/gen_he2.done ]; do
  grep -h -q -E 'Traceback|Killed|out of memory|CUDA error|No space' $B/comb_he2.log $B/geneval_he2.log 2>/dev/null && { log "eval h2: FAILED in generation (see $B/comb_he2.log, geneval_he2.log)"; exit 1; }
  sleep 30
done
E=$L/eval_h2; rm -rf $E; mkdir -p $E/pass && cp $B/eval_he2.json $E/gen.json || { log "eval h2: no generation"; exit 1; }
python3 scripts/rl_list.py evalin $E > /dev/null
python3 - $E <<'P'
import json, sys
e = sys.argv[1]
ev = json.load(open(f"{e}/ev_in.json", encoding="utf-8"))
s = [{"id": "t07|" + x["id"].split("|")[0] + "|" + x["id"].split("|")[1][1:], "register": x["register"], "text": x["new"]}
     for x in ev if x["id"].split("|")[1][0] == "S"]
json.dump(s, open(f"{e}/s.json", "w", encoding="utf-8"), ensure_ascii=False)
P
log "eval h2: generated; scoring (API, reasoned answers only)"
for sweep in 1 2; do
  for r in 0 1 2 3 4 5 6 7; do
    SEED=403 ROT=$r WORKERS=$W python3 scripts/sol_list.py $E/ev_in.json $E/pass/h_$r.jsonl >> $L/sol.log 2>&1 &
    LIST_PROMPT=check SEED=403 ROT=$r WORKERS=$W python3 scripts/sol_list.py $E/ev_in.json $E/pass/c_$r.jsonl >> $L/sol.log 2>&1 &
  done
  for p in 1 2; do
    WORKERS=30 python3 scripts/codex_absolute.py $E/a.json $E/abs$p.jsonl >> $L/sol.log 2>&1 &
    WORKERS=30 python3 scripts/codex_absolute.py $E/s.json $E/abs_s$p.jsonl >> $L/sol.log 2>&1 &
  done
  wait
done
python3 scripts/rl_list.py agg $E/hum.jsonl human $E/pass/h_{0..7}.jsonl >> $L/sol.log
python3 scripts/rl_list.py agg $E/chk.jsonl check $E/pass/c_{0..7}.jsonl >> $L/sol.log
python3 scripts/rl_list.py evalstats $E H-r2 $L/curve_h2.jsonl >> $L/status.txt
log "eval h2: DONE"
