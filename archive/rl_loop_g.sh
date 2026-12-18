#!/bin/bash
# Line G GRPO loop (2026-12-15, user: "make an overnight plan, run till 9am"). Same as rl_loop_f.sh (findings §25-26) plus: reward
# settings via env (HW, COPYW, DECOPY passed to scripts/rl_list.py rows), round 1 = the chosen small-test model (pre-seeded as
# rl_g1, its rows in data/rl/G/r1), no new round starts after START_BY (default 08:00), final eval of the last policy, and the extra
# stop rules in rl_list.py evalstats. Runs ON the box (cd /root/work/hz), Sol via the API.
# usage: HW=.. COPYW=.. DECOPY=0 bash scripts/rl_loop_g.sh FIRST_ROUND LAST_ROUND
K0=$1; K1=$2
cd /root/work/hz
export ROOT=/root/work/hz CODEX_MODEL=gpt-6.2-sol SOL_BACKEND=api
L=data/rl/G; B=/root/work/rl; LR=${LR:-1e-5}; W=${LISTW:-25}; START_BY=${START_BY:-0800}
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
  for p in 1 2; do WORKERS=40 python3 scripts/codex_absolute.py $e/a.json $e/abs1.jsonl >> $L/sol.log 2>&1 & WORKERS=40 python3 scripts/codex_absolute.py $e/a.json $e/abs2.jsonl >> $L/sol.log 2>&1 & wait; done
  python3 scripts/rl_list.py evalstats $e $2 $L/curve.jsonl >> $L/status.txt; [ $? = 3 ] && touch $L/STOP
  return 0
}
gen() {  # tag, adapter, with_samples(1/0)
  cat > $B/gen_g$1.sh <<EOF
source /root/work/venv2/bin/activate
cd $B
rm -rf comb && python dpo_train.py --combine s4r7m6_ep3 $2 comb > comb_g$1.log 2>&1
$( [ $3 = 1 ] && echo "N=6 TEMP=0.8 python writer_gen.py prompts_g$1.json samples_g$1.json g$1 comb > gen_g$1.log 2>&1" )
N=4 TEMP=0.7 python writer_gen.py eval30.json eval_g$1.json evg$1 comb > geneval_g$1.log 2>&1
touch gen_g$1.done
EOF
  rm -f $B/gen_g$1.done
  (setsid nohup bash $B/gen_g$1.sh < /dev/null > /dev/null 2>&1 &)
}

last=$((K0 - 1))
for k in $(seq $K0 $K1); do
  [ -f $L/STOP ] && die "stop rule fired on the last eval (see curve.jsonl)"
  [ "$(date +%H%M)" \> "$START_BY" ] && [ "$(date +%H%M)" \< "1200" ] && { log "r$k: not started (after $START_BY)"; break; }
  D=$L/r$k; mkdir -p $D
  python3 scripts/rl_round.py prompts G $k $D > /dev/null && cp $D/prompts.json $B/prompts_g$k.json || die "prompts"
  gen $k rl_g$((k - 1)) 1
  log "r$k: generating (policy = SFT + rl_g$((k - 1)))"
  waitf gen_g$k.done "$B/comb_g$k.log $B/gen_g$k.log $B/geneval_g$k.log"
  cp $B/samples_g$k.json $D/samples.json || die "samples"
  mkdir -p $D/eval && cp $B/eval_g$k.json $D/eval/gen.json || die "eval gen"
  log "r$k: gate $(python3 scripts/dpo_pairs.py gate $D/samples.json $D); $(python3 scripts/rl_list.py listin $D)"
  listscore $D $D/list_in.json 6 4 $((300 + k))
  log "r$k: $(python3 scripts/rl_list.py rows $D)"
  cp $D/grpo_rows.jsonl $B/rows_g$k.jsonl
  rm -f $B/train_g$k.done
  cat > $B/train_g$k.sh <<EOF
source /root/work/venv2/bin/activate
cd $B
BASE_ADAPTER=s4r7m6_ep3 INIT_ADAPTER=rl_g$((k - 1)) MODEL=/root/work/models/Qwen3-4B LR=$LR EPOCHS=1 ACCUM=24 BETA=0.04 python grpo_train.py rows_g$k.jsonl gt_g$k > train_g$k.log 2>&1
mv gt_g$k/adapter_ep1 rl_g$k && cp gt_g$k/log.jsonl rl_g$k/train_log.jsonl && rm -rf gt_g$k samples_g$k.json && touch train_g$k.done
EOF
  (setsid nohup bash $B/train_g$k.sh < /dev/null > /dev/null 2>&1 &)
  log "r$k: training (LR $LR)"
  evalrun $D/eval G-r$((k - 1)) $((400 + k)) &
  waitf train_g$k.done "$B/train_g$k.log"
  log "r$k: trained; $(tail -2 $B/rl_g$k/train_log.jsonl | head -1)"
  wait
  log "r$k: eval of G-r$((k - 1)) $(tail -1 $L/curve.jsonl)"
  last=$k
  [ $k -ge 4 ] && rm -rf $B/rl_g$((k - 3))
done
[ -f $L/STOP ] && die "stop rule fired on the last eval (see curve.jsonl)"
E=$L/final_r$last/eval; mkdir -p $E
gen e$last rl_g$last 0
waitf gen_ge$last.done "$B/comb_ge$last.log $B/geneval_ge$last.log"
cp $B/eval_ge$last.json $E/gen.json && evalrun $E G-r$last 499
log "ALL ROUNDS DONE (last policy G-r$last)"
