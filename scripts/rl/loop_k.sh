#!/bin/bash
# Line K GRPO loop (2026-12-15 user: "use C2 as the base and conduct RL on it ... only fatal failure triggers the gates").
# Copy of archive/rl_loop_h.sh with: start model = C2 ep4 (START, merged in memory as BASE_ADAPTER), round 1 samples from it, no
# teacher, drafts C2 was trained on excluded (EXCLUDE), stop rules = fatal only (STOP_MODE=fatal in rl/listwise.py evalstats). Evals
# still score the s4r7m6 rewrites side by side and single-text in the same run (success = more usable than s4r7m6). Runs ON the
# box, Sol via API. loop_k2.sh = the same loop with half of each round's samples written on paratera2.
# usage: HW=.. EW=.. MW=.. COPYW=.. DECOPY=0 bash scripts/rl/loop_k.sh FIRST_ROUND LAST_ROUND
K0=$1; K1=$2
L=data/rl/K
source "$(dirname "$0")/../lib.sh"
export STOP_MODE=fatal
export EXCLUDE=${EXCLUDE:-data/sft_gemini/clean1/train.jsonl,data/sft_gemini/clean1/val.jsonl}
LR=${LR:-1e-5}; START=${START:-c2/adapter_ep4}
mkdir -p $L
gen() {  # tag, policy (START or rl_kN), with_samples(1/0)
  cat > $B/gen_k$1.sh <<EOF
$(boxenv)
$( [ $2 = START ] || echo "rm -rf comb && python -m humanize.train.dpo --combine $START $2 comb > comb_k$1.log 2>&1" )
$( [ $3 = 1 ] && echo "N=6 TEMP=0.8 python -m humanize.writer.gen prompts_k$1.json samples_k$1.json k$1 $( [ $2 = START ] && echo $START || echo comb ) > gen_k$1.log 2>&1" )
$( [ $2 = START ] || echo "N=4 TEMP=0.7 python -m humanize.writer.gen eval30.json eval_k$1.json evk$1 comb > geneval_k$1.log 2>&1" )
touch gen_k$1.done
EOF
  rm -f $B/gen_k$1.done
  (setsid nohup bash $B/gen_k$1.sh < /dev/null > /dev/null 2>&1 &)
}

last=$((K0 - 1))
for k in $(seq $K0 $K1); do
  [ -f $L/STOP ] && die "fatal stop rule fired on the last eval (see curve.jsonl)"
  D=$L/r$k; mkdir -p $D
  $PY.rl.rounds prompts K $k $D > /dev/null && cp $D/prompts.json $B/prompts_k$k.json || die "prompts"
  pol=rl_k$((k - 1)); [ $k = 1 ] && pol=START
  gen $k $pol 1
  log "r$k: generating (policy = $pol)"
  waitf gen_k$k.done "$B/comb_k$k.log $B/gen_k$k.log $B/geneval_k$k.log"
  cp $B/samples_k$k.json $D/samples.json || die "samples"
  [ $k = 1 ] || { mkdir -p $D/eval && cp $B/eval_k$k.json $D/eval/gen.json; } || die "eval gen"
  log "r$k: gate $($PY.rl.gate gate $D/samples.json $D); $($PY.rl.listwise listin $D)"
  listscore $D $D/list_in.json ${HP:-6} 4 $((700 + k))
  log "r$k: $($PY.rl.listwise rows $D)"
  cp $D/grpo_rows.jsonl $B/rows_k$k.jsonl
  rm -f $B/train_k$k.done
  cat > $B/train_k$k.sh <<EOF
$(boxenv)
BASE_ADAPTER=$START $( [ $k = 1 ] || echo INIT_ADAPTER=rl_k$((k - 1)) ) MODEL=/root/work/models/Qwen3-4B LR=$LR EPOCHS=1 ACCUM=24 BETA=0.04 python -m humanize.train.grpo rows_k$k.jsonl gt_k$k > train_k$k.log 2>&1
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
E=$L/final_r$last/eval; mkdir -p $E
gen e$last rl_k$last 0
waitf gen_ke$last.done "$B/comb_ke$last.log $B/geneval_ke$last.log"
cp $B/eval_ke$last.json $E/gen.json && evalrun $E K-r$last 899
log "ALL ROUNDS DONE (last policy K-r$last)"
