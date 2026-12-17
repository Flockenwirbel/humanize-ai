#!/bin/bash
# Line K GRPO loop (2026-12-15 user: "use C2 as the base and conduct RL on it ... only fatal failure triggers the gates").
# Copy of rl_loop_h.sh with: start model = C2 ep4 (START, merged in memory as BASE_ADAPTER), round 1 samples from it, no teacher,
# drafts C2 was trained on excluded (EXCLUDE), stop rules = fatal only (STOP_MODE=fatal in rl_list.py evalstats). Evals still score
# the s4r7m6 rewrites side by side and single-text in the same run (success = more usable than s4r7m6). Runs ON the box, Sol via API.
# usage: HW=.. EW=.. MW=.. COPYW=.. DECOPY=0 bash scripts/rl_loop_k.sh FIRST_ROUND LAST_ROUND
# k2 (2026-12-15 user: "freely schedule these 2 containers to speed up"): same loop, but each round's training samples are split in
# halves; paratera2 writes half b (driven from the Mac by data/rl/K_relay.sh, marker need_p2_kN), paratera 1 writes half a and the
# eval rewrites. If half b is not back within P2_WAIT s, paratera 1 writes it itself. Started at round K0 > 1: waits for train_k(K0-1).
K0=$1; K1=$2
cd /root/work/hz
export ROOT=/root/work/hz CODEX_MODEL=gpt-6.2-sol SOL_BACKEND=api STOP_MODE=fatal
export EXCLUDE=${EXCLUDE:-data/sft_gemini/clean1/train.jsonl,data/sft_gemini/clean1/val.jsonl}
L=data/rl/K; B=/root/work/rl; LR=${LR:-1e-5}; W=${LISTW:-25}; START=${START:-c2/adapter_ep4}
mkdir -p $L
log() { echo "$(date +%H:%M) $*" >> $L/status.txt; }
die() { log "STOP: $*"; exit 1; }
waitf() {  # marker, logs
  until [ -f $B/$1 ]; do
    grep -h -q -E 'Traceback|Killed|out of memory|CUDA error|No space' $2 2>/dev/null && die "box failure waiting for $1"
    sleep 60
  done
}
listscore() {  # dir, input, human passes, check passes, seed -> dir/hum.jsonl, dir/chk.jsonl (two sweeps; the second fills failed calls)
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
evalrun() {  # dir, label, seed -> curve line; touches STOP when a (fatal) stop rule fires
  local e=$1
  python3 scripts/rl_list.py evalin $e > /dev/null
  listscore $e $e/ev_in.json 8 8 $3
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
gen() {  # tag, policy (START or rl_kN), with_samples(1/0)
  local P=$( [ $2 = START ] && echo $START || echo comb )
  if [ $3 = 1 ]; then  # split the prompts: half a here, half b on paratera2 (via the Mac relay)
    python3 - $B/prompts_k$1.json <<'E'
import json, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
json.dump(p[0::2], open(sys.argv[1].replace(".json", "_a.json"), "w", encoding="utf-8"), ensure_ascii=False)
json.dump(p[1::2], open(sys.argv[1].replace(".json", "_b.json"), "w", encoding="utf-8"), ensure_ascii=False)
E
    rm -f $B/samples_k$1_b.json; echo "$2" > $B/need_p2_k$1
  fi
  cat > $B/gen_k$1.sh <<EOF
source /root/work/venv2/bin/activate
cd $B
$( [ $2 = START ] || echo "rm -rf comb && python dpo_train.py --combine $START $2 comb > comb_k$1.log 2>&1" )
$( [ $3 = 1 ] && echo "N=6 TEMP=0.8 python writer_gen.py prompts_k$1_a.json samples_k$1_a.json k$1 $P > gen_k$1.log 2>&1" )
$( [ $2 = START ] || echo "N=4 TEMP=0.7 python writer_gen.py eval30.json eval_k$1.json evk$1 comb > geneval_k$1.log 2>&1" )
if [ $3 = 1 ]; then
  t=0; until [ -f samples_k$1_b.json ] || [ \$t -ge ${P2_WAIT:-1500} ]; do sleep 20; t=\$((t + 20)); done
  [ -f samples_k$1_b.json ] || { rm -f need_p2_k$1; N=6 TEMP=0.8 python writer_gen.py prompts_k$1_b.json samples_k$1_b.json k$1 $P > gen_k$1_b.log 2>&1; }
  python3 -c "import json; json.dump(json.load(open('samples_k$1_a.json')) + json.load(open('samples_k$1_b.json')), open('samples_k$1.json', 'w'), ensure_ascii=False)"
fi
touch gen_k$1.done
EOF
  rm -f $B/gen_k$1.done
  (setsid nohup bash $B/gen_k$1.sh < /dev/null > /dev/null 2>&1 &)
}
[ $K0 -gt 1 ] && waitf train_k$((K0 - 1)).done "$B/train_k$((K0 - 1)).log"

last=$((K0 - 1))
for k in $(seq $K0 $K1); do
  [ -f $L/STOP ] && die "fatal stop rule fired on the last eval (see curve.jsonl)"
  D=$L/r$k; mkdir -p $D
  python3 scripts/rl_round.py prompts K $k $D > /dev/null && cp $D/prompts.json $B/prompts_k$k.json || die "prompts"
  pol=rl_k$((k - 1)); [ $k = 1 ] && pol=START
  if [ -f $B/gen_k$k.done ] && [ -f $B/samples_k$k.json ]; then  # resume after a Sol outage: samples already written
    rm -rf $D/pass $D/hum.jsonl $D/chk.jsonl $D/eval; log "r$k: resume (samples and eval rewrites already written)"
  else
    gen $k $pol 1
    log "r$k: generating (policy = $pol)"
  fi
  waitf gen_k$k.done "$B/comb_k$k.log $B/gen_k$k.log $B/geneval_k$k.log"
  cp $B/samples_k$k.json $D/samples.json || die "samples"
  [ $k = 1 ] || { mkdir -p $D/eval && cp $B/eval_k$k.json $D/eval/gen.json; } || die "eval gen"
  log "r$k: gate $(python3 scripts/dpo_pairs.py gate $D/samples.json $D); $(python3 scripts/rl_list.py listin $D)"
  listscore $D $D/list_in.json ${HP:-6} 4 $((700 + k))
  log "r$k: $(python3 scripts/rl_list.py rows $D)"
  cp $D/grpo_rows.jsonl $B/rows_k$k.jsonl
  rm -f $B/train_k$k.done
  cat > $B/train_k$k.sh <<EOF
source /root/work/venv2/bin/activate
cd $B
BASE_ADAPTER=$START $( [ $k = 1 ] || echo INIT_ADAPTER=rl_k$((k - 1)) ) MODEL=/root/work/models/Qwen3-4B LR=$LR EPOCHS=1 ACCUM=24 BETA=0.04 python grpo_train.py rows_k$k.jsonl gt_k$k > train_k$k.log 2>&1
mv gt_k$k/adapter_ep1 rl_k$k && cp gt_k$k/log.jsonl rl_k$k/train_log.jsonl && rm -rf gt_k$k samples_k$k.json && touch train_k$k.done
EOF
  (setsid nohup bash $B/train_k$k.sh < /dev/null > /dev/null 2>&1 &)
  log "r$k: training (LR $LR)"
  [ $k = 1 ] || evalrun $D/eval K-r$((k - 1)) $((800 + k)) &
  waitf train_k$k.done "$B/train_k$k.log"
  log "r$k: trained; $(tail -2 $B/rl_k$k/train_log.jsonl | head -1)"
  wait
  [ $k = 1 ] || log "r$k: eval of K-r$((k - 1)) $(tail -1 $L/curve.jsonl)"
  last=$k
  [ $k -ge 3 ] && rm -rf $B/rl_k$((k - 2))
done
[ -f $L/STOP ] && die "fatal stop rule fired on the last eval (see curve.jsonl)"
# REEVAL=k: rescore round k's eval rewrites (policy K-r(k-1)) after a Sol outage, alongside the final eval
[ -n "$REEVAL" ] && { rm -rf $L/r$REEVAL/eval/pass $L/r$REEVAL/eval/hum.jsonl $L/r$REEVAL/eval/chk.jsonl
  evalrun $L/r$REEVAL/eval K-r$((REEVAL - 1)) $((800 + REEVAL)) & }
E=$L/final_r$last/eval; mkdir -p $E
gen e$last rl_k$last 0
waitf gen_ke$last.done "$B/comb_ke$last.log $B/geneval_ke$last.log"
cp $B/eval_ke$last.json $E/gen.json && evalrun $E K-r$last 899
wait
log "ALL ROUNDS DONE (last policy K-r$last)"
