#!/bin/bash
# Line F GRPO loop (2026-12-14, user "Go"), runs ON the box (cd /root/work/hz), Sol via the API.
# usage: bash scripts/rl_loop_f.sh FIRST_ROUND LAST_ROUND
# Round k: [k=1: SFT student's own samples pre-copied to data/rl/F/r1/samples.json] else combine SFT + rl_r{k-1} -> 300 drafts x 6
# (T 0.8) + eval30 x 4 (T 0.7); gate; side-by-side Sol (scripts/sol_list.py) 6 rotated passes x {human, check} -> reward
# (scripts/rl_list.py rows) -> GRPO update -> rl_r{k}. Meanwhile the policy after round k-1 is evaluated: side by side with the SFT
# student's eval rewrites (8 rotated passes x {human, check}) + single-text Sol twice (usable). Stop rule: single-text Sol < SFT - 0.5.
K0=$1; K1=$2
cd /root/work/hz
export ROOT=/root/work/hz CODEX_MODEL=gpt-6.2-sol SOL_BACKEND=api
L=data/rl/F; B=/root/work/rl; LR=${LR:-1e-5}; W=${LISTW:-25}
mkdir -p $L
log() { echo "$(date +%H:%M) $*" >> $L/status.txt; }
die() { log "STOP: $*"; exit 1; }
waitf() {  # marker, logs
  until [ -f $B/$1 ]; do
    grep -h -q -E 'Traceback|Killed|out of memory|CUDA error' $2 2>/dev/null && die "box failure waiting for $1"
    sleep 60
  done
}
listscore() {  # dir, input, passes, seed -> dir/hum.jsonl, dir/chk.jsonl (two sweeps; the second fills failed calls)
  local d=$1 in=$2 n=$3 sd=$4
  mkdir -p $d/pass
  for sweep in 1 2; do
    for r in $(seq 0 $((n - 1))); do
      SEED=$sd ROT=$r WORKERS=$W python3 scripts/sol_list.py $in $d/pass/h_$r.jsonl >> $L/sol.log 2>&1 &
      LIST_PROMPT=check SEED=$sd ROT=$r WORKERS=$W python3 scripts/sol_list.py $in $d/pass/c_$r.jsonl >> $L/sol.log 2>&1 &
    done
    wait
  done
  python3 scripts/rl_list.py agg $d/hum.jsonl human $(for r in $(seq 0 $((n - 1))); do echo $d/pass/h_$r.jsonl; done) >> $L/sol.log
  python3 scripts/rl_list.py agg $d/chk.jsonl check $(for r in $(seq 0 $((n - 1))); do echo $d/pass/c_$r.jsonl; done) >> $L/sol.log
  python3 - "$in" "$d" "$n" <<'E' || die "side-by-side scoring incomplete in $d (see $L/sol.log)"
import json, sys
inp, d, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
ids = {x["id"] for x in json.load(open(inp))}
for f in ("hum", "chk"):
    full = {json.loads(l)["id"] for l in open(f"{d}/{f}.jsonl") if json.loads(l)["n"] == n}
    if len(full) < 0.9 * len(ids):
        sys.exit(1)
E
}
evalrun() {  # dir, label -> curve line; touches STOP on the stop rule
  local e=$1
  python3 scripts/rl_list.py evalin $e > /dev/null
  listscore $e $e/ev_in.json 8 $((100 + k))
  for p in 1 2; do WORKERS=40 python3 scripts/codex_absolute.py $e/a.json $e/abs1.jsonl >> $L/sol.log 2>&1 & WORKERS=40 python3 scripts/codex_absolute.py $e/a.json $e/abs2.jsonl >> $L/sol.log 2>&1 & wait; done
  python3 scripts/rl_list.py evalstats $e $2 $L/curve.jsonl >> $L/status.txt; [ $? = 3 ] && touch $L/STOP
  return 0
}
gen() {  # round, adapter, with_samples(1/0)
  cat > $B/gen_f$1.sh <<EOF
source /root/work/venv2/bin/activate
cd $B
rm -rf comb && python dpo_train.py --combine s4r7m6_ep3 $2 comb > comb_f$1.log 2>&1
$( [ $3 = 1 ] && echo "N=6 TEMP=0.8 python writer_gen.py prompts_f$1.json samples_f$1.json f$1 comb > gen_f$1.log 2>&1" )
N=4 TEMP=0.7 python writer_gen.py eval30.json eval_f$1.json evf$1 comb > geneval_f$1.log 2>&1
touch gen_f$1.done
EOF
  (setsid nohup bash $B/gen_f$1.sh < /dev/null > /dev/null 2>&1 &)
}

for k in $(seq $K0 $K1); do
  [ -f $L/STOP ] && die "stop rule fired on the last eval (see curve.jsonl)"
  D=$L/r$k; mkdir -p $D
  if [ $k -gt 1 ]; then
    python3 scripts/rl_round.py prompts F $k $D > /dev/null && cp $D/prompts.json $B/prompts_f$k.json || die "prompts"
    rm -f $B/gen_f$k.done; gen $k rl_f$((k - 1)) 1
    log "r$k: generating (policy = SFT + rl_f$((k - 1)))"
    waitf gen_f$k.done "$B/comb_f$k.log $B/gen_f$k.log $B/geneval_f$k.log"
    cp $B/samples_f$k.json $D/samples.json || die "samples"
    mkdir -p $D/eval && cp $B/eval_f$k.json $D/eval/gen.json || die "eval gen"
  fi
  [ -f $D/samples.json ] || die "no samples for r$k"
  log "r$k: gate $(python3 scripts/dpo_pairs.py gate $D/samples.json $D); $(python3 scripts/rl_list.py listin $D)"
  listscore $D $D/list_in.json 6 $k
  log "r$k: $(python3 scripts/rl_list.py rows $D)"
  cp $D/grpo_rows.jsonl $B/rows_f$k.jsonl
  INIT=$([ $k -gt 1 ] && echo "INIT_ADAPTER=rl_f$((k - 1))")
  rm -f $B/train_f$k.done
  cat > $B/train_f$k.sh <<EOF
source /root/work/venv2/bin/activate
cd $B
BASE_ADAPTER=s4r7m6_ep3 $INIT MODEL=/root/work/models/Qwen3-4B LR=$LR EPOCHS=1 ACCUM=24 BETA=0.04 python grpo_train.py rows_f$k.jsonl gt_f$k > train_f$k.log 2>&1
mv gt_f$k/adapter_ep1 rl_f$k && cp gt_f$k/log.jsonl rl_f$k/train_log.jsonl && rm -rf gt_f$k samples_f$k.json && touch train_f$k.done
EOF
  (setsid nohup bash $B/train_f$k.sh < /dev/null > /dev/null 2>&1 &)
  log "r$k: training (LR $LR)"
  [ $k -gt 1 ] && { evalrun $D/eval F-r$((k - 1)) & }
  waitf train_f$k.done "$B/train_f$k.log"
  log "r$k: trained; $(tail -2 $B/rl_f$k/train_log.jsonl | head -1)"
  wait
  [ $k -gt 1 ] && log "r$k: eval of F-r$((k - 1)) $(tail -1 $L/curve.jsonl)"
  [ $k -ge 4 ] && rm -rf $B/rl_f$((k - 3))
done
# eval of the last policy
[ -f $L/STOP ] && die "stop rule fired on the last eval (see curve.jsonl)"
E=$L/final_r$K1/eval; mkdir -p $E
rm -f $B/gen_fe$K1.done; gen e$K1 rl_f$K1 0
waitf gen_fe$K1.done "$B/comb_fe$K1.log $B/geneval_fe$K1.log"
cp $B/eval_fe$K1.json $E/gen.json; k=$((K1 + 1)); evalrun $E F-r$K1
log "ALL ROUNDS DONE"
