#!/bin/bash
# Line H GRPO loop (2026-12-15 user: "penalise all errors heavily and retry"; EW env); copy of rl_loop_g.sh with line H names. Same as rl_loop_f.sh (findings §25-26) plus: reward
# settings via env (HW, COPYW, DECOPY passed to scripts/rl_list.py rows), round 1 = the chosen small-test model (pre-seeded as
# rl_h1, its rows in data/rl/H/r1), no new round starts after START_BY (default none), final eval of the last policy, and the extra
# stop rules in rl_list.py evalstats. Runs ON the box (cd /root/work/hz), Sol via the API.
# usage: HW=.. EW=.. COPYW=.. DECOPY=0 bash scripts/rl_loop_h.sh FIRST_ROUND LAST_ROUND
K0=$1; K1=$2
cd /root/work/hz
export ROOT=/root/work/hz CODEX_MODEL=gpt-6.2-sol SOL_BACKEND=api
L=data/rl/H; B=/root/work/rl; LR=${LR:-1e-5}; W=${LISTW:-25}; START_BY=${START_BY:-9999}
mkdir -p $L
log() { echo "$(date +%H:%M) $*" >> $L/status.txt; }
die() { log "STOP: $*"; exit 1; }
waitf() {  # marker, logs
  until [ -f $B/$1 ]; do
    grep -h -q -E 'Traceback|Killed|out of memory|CUDA error' $2 2>/dev/null && die "box failure waiting for $1"
    sleep 60
  done
}
listscore() {  # dir, input, human passes, check passes, seed -> dir/hum.jsonl, dir/chk.jsonl (two sweeps; the second fills failed calls)
  # 2026-12-15 (user chose option 1): training check call 4 passes instead of 6 (no position bias in that call); human call keeps full rotation
  local d=$1 in=$2 nh=$3 nc=$4 sd=$5
  mkdir -p $d/pass
  for sweep in 1 2; do
    for r in $(seq 0 $((nh - 1))); do
      SEED=$sd ROT=$r WORKERS=$W python3 scripts/sol_list.py $in $d/pass/h_$r.jsonl >> $L/sol.log 2>&1 &
    done
    for r in $(seq 0 $((nc - 1))); do
      LIST_PROMPT=check SEED=$sd ROT=$r WORKERS=$W python3 scripts/sol_list.py $in $d/pass/c_$r.jsonl >> $L/sol.log 2>&1 &
    done
    wait
  done
  python3 scripts/rl_list.py agg $d/hum.jsonl human $(for r in $(seq 0 $((nh - 1))); do echo $d/pass/h_$r.jsonl; done) >> $L/sol.log
  python3 scripts/rl_list.py agg $d/chk.jsonl check $(for r in $(seq 0 $((nc - 1))); do echo $d/pass/c_$r.jsonl; done) >> $L/sol.log
  python3 - "$in" "$d" "$nh" "$nc" <<'E' || die "side-by-side scoring incomplete in $d (see $L/sol.log)"
import json, sys
inp, d, nh, nc = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
ids = {x["id"] for x in json.load(open(inp))}
for f, n in (("hum", nh), ("chk", nc)):
    full = {json.loads(l)["id"] for l in open(f"{d}/{f}.jsonl") if json.loads(l)["n"] == n}
    if len(full) < 0.9 * len(ids):
        sys.exit(1)
E
}
evalrun() {  # dir, label, seed -> curve line; touches STOP when a stop rule fires
  local e=$1
  python3 scripts/rl_list.py evalin $e > /dev/null
  listscore $e $e/ev_in.json 8 8 $3
  # SFT rewrites scored single-text in the same run (findings §28) -> evalstats uses abs_s1/abs_s2 for usable and the Sol stop rule
  python3 - $e <<'P'
import json, sys
e = sys.argv[1]
ev = json.load(open(f"{e}/ev_in.json", encoding="utf-8"))
json.dump([{"id": "t07|" + x["id"].split("|")[0] + "|" + x["id"].split("|")[1][1:], "register": x["register"], "text": x["new"]}
           for x in ev if x["id"].split("|")[1][0] == "S"], open(f"{e}/s.json", "w", encoding="utf-8"), ensure_ascii=False)
P
  for sweep in 1 2; do
    for p in 1 2; do
      WORKERS=30 python3 scripts/codex_absolute.py $e/a.json $e/abs$p.jsonl >> $L/sol.log 2>&1 &
      WORKERS=30 python3 scripts/codex_absolute.py $e/s.json $e/abs_s$p.jsonl >> $L/sol.log 2>&1 &
    done
    wait
  done
  python3 scripts/rl_list.py evalstats $e $2 $L/curve.jsonl >> $L/status.txt; [ $? = 3 ] && touch $L/STOP
  return 0
}
gen() {  # tag, adapter, with_samples(1/0)
  cat > $B/gen_h$1.sh <<EOF
source /root/work/venv2/bin/activate
cd $B
$( [ $2 = SFT ] || echo "rm -rf comb && python dpo_train.py --combine s4r7m6_ep3 $2 comb > comb_h$1.log 2>&1" )
$( [ $3 = 1 ] && echo "N=6 TEMP=0.8 python writer_gen.py prompts_h$1.json samples_h$1.json h$1 $( [ $2 = SFT ] && echo s4r7m6_ep3 || echo comb ) > gen_h$1.log 2>&1" )
$( [ $2 = SFT ] || echo "N=4 TEMP=0.7 python writer_gen.py eval30.json eval_h$1.json evh$1 comb > geneval_h$1.log 2>&1" )
touch gen_h$1.done
EOF
  rm -f $B/gen_h$1.done
  (setsid nohup bash $B/gen_h$1.sh < /dev/null > /dev/null 2>&1 &)
}

last=$((K0 - 1))
for k in $(seq $K0 $K1); do
  [ -f $L/STOP ] && die "stop rule fired on the last eval (see curve.jsonl)"
  [ "$(date +%H%M)" \> "$START_BY" ] && [ "$(date +%H%M)" \< "1200" ] && { log "r$k: not started (after $START_BY)"; break; }
  D=$L/r$k; mkdir -p $D
  python3 scripts/rl_round.py prompts H $k $D > /dev/null && cp $D/prompts.json $B/prompts_h$k.json || die "prompts"
  pol=rl_h$((k - 1)); [ $k = 1 ] && pol=SFT  # round 1 samples from the SFT student itself (2026-12-15: no no-teacher round)
  gen $k $pol 1
  log "r$k: generating (policy = $pol)"
  waitf gen_h$k.done "$B/comb_h$k.log $B/gen_h$k.log $B/geneval_h$k.log"
  cp $B/samples_h$k.json $D/samples.json || die "samples"
  if [ -n "$TEACHER" ]; then  # teacher-guided GRPO (2026-12-15 user: "we CAN ask a teacher to guide"): + the Gemini rewrite as sample "T"
    python3 - $D/samples.json "$TEACHER" <<'E' || die "teacher samples"
import json, sys
S, tk = json.load(open(sys.argv[1], encoding="utf-8")), json.load(open(sys.argv[2], encoding="utf-8"))
seen = {}
for s in S:
    seen.setdefault(s["source_id"], s["register"])
S += [{"arm": "teacher", "sample": "T", "source_id": i, "register": r, "text": tk[i], "finish": "stop"} for i, r in seen.items() if i in tk]
json.dump(S, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
E
  fi
  [ $k = 1 ] || { mkdir -p $D/eval && cp $B/eval_h$k.json $D/eval/gen.json; } || die "eval gen"
  log "r$k: gate $(python3 scripts/dpo_pairs.py gate $D/samples.json $D); $(python3 scripts/rl_list.py listin $D)"
  listscore $D $D/list_in.json ${HP:-6} 4 $((300 + k))  # HP 7 with the teacher (7 versions: full rotation)
  log "r$k: $(python3 scripts/rl_list.py rows $D)"
  cp $D/grpo_rows.jsonl $B/rows_h$k.jsonl
  rm -f $B/train_h$k.done
  cat > $B/train_h$k.sh <<EOF
source /root/work/venv2/bin/activate
cd $B
BASE_ADAPTER=s4r7m6_ep3 $( [ $k = 1 ] || echo INIT_ADAPTER=rl_h$((k - 1)) ) MODEL=/root/work/models/Qwen3-4B LR=$LR EPOCHS=1 ACCUM=24 BETA=0.04 python grpo_train.py rows_h$k.jsonl gt_h$k > train_h$k.log 2>&1
mv gt_h$k/adapter_ep1 rl_h$k && cp gt_h$k/log.jsonl rl_h$k/train_log.jsonl && rm -rf gt_h$k samples_h$k.json && touch train_h$k.done
EOF
  (setsid nohup bash $B/train_h$k.sh < /dev/null > /dev/null 2>&1 &)
  log "r$k: training (LR $LR)"
  [ $k = 1 ] || evalrun $D/eval H-r$((k - 1)) $((400 + k)) &
  waitf train_h$k.done "$B/train_h$k.log"
  log "r$k: trained; $(tail -2 $B/rl_h$k/train_log.jsonl | head -1)"
  wait
  [ $k = 1 ] || log "r$k: eval of H-r$((k - 1)) $(tail -1 $L/curve.jsonl)"
  last=$k
  [ $k -ge 4 ] && rm -rf $B/rl_h$((k - 3))
done
[ -f $L/STOP ] && die "stop rule fired on the last eval (see curve.jsonl)"
E=$L/final_r$last/eval; mkdir -p $E
gen e$last rl_h$last 0
waitf gen_he$last.done "$B/comb_he$last.log $B/geneval_he$last.log"
cp $B/eval_he$last.json $E/gen.json && evalrun $E H-r$last 499
log "ALL ROUNDS DONE (last policy H-r$last)"
