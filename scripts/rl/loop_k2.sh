#!/bin/bash
# Line K GRPO loop, two-box version (2026-12-15 user: "freely schedule these 2 containers to speed up"). Same loop as loop_k.sh, but
# each round's training samples are split in halves; paratera2 writes half b (driven from the Mac by data/rl/K_relay.sh, marker
# need_p2_kN), paratera 1 writes half a and the eval rewrites. If half b is not back within P2_WAIT s, paratera 1 writes it itself.
# Started at round K0 > 1: waits for train_k(K0-1). REEVAL=k: rescore round k's eval rewrites alongside the final eval.
# usage: HW=.. EW=.. MW=.. COPYW=.. DECOPY=0 bash scripts/rl/loop_k2.sh FIRST_ROUND LAST_ROUND
K0=$1; K1=$2
L=data/rl/K
source "$(dirname "$0")/../lib.sh"
export STOP_MODE=fatal
export EXCLUDE=${EXCLUDE:-data/sft_gemini/clean1/train.jsonl,data/sft_gemini/clean1/val.jsonl}
LR=${LR:-1e-5}; START=${START:-c2/adapter_ep4}
mkdir -p $L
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
$(boxenv)
$( [ $2 = START ] || echo "rm -rf comb && python -m humanize.train.dpo --combine $START $2 comb > comb_k$1.log 2>&1" )
$( [ $3 = 1 ] && echo "N=6 TEMP=0.8 python -m humanize.writer.gen prompts_k$1_a.json samples_k$1_a.json k$1 $P > gen_k$1.log 2>&1" )
$( [ $2 = START ] || echo "N=4 TEMP=0.7 python -m humanize.writer.gen eval30.json eval_k$1.json evk$1 comb > geneval_k$1.log 2>&1" )
if [ $3 = 1 ]; then
  t=0; until [ -f samples_k$1_b.json ] || [ \$t -ge ${P2_WAIT:-1500} ]; do sleep 20; t=\$((t + 20)); done
  [ -f samples_k$1_b.json ] || { rm -f need_p2_k$1; N=6 TEMP=0.8 python -m humanize.writer.gen prompts_k$1_b.json samples_k$1_b.json k$1 $P > gen_k$1_b.log 2>&1; }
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
  $PY.rl.rounds prompts K $k $D > /dev/null && cp $D/prompts.json $B/prompts_k$k.json || die "prompts"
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
[ -n "$REEVAL" ] && { rm -rf $L/r$REEVAL/eval/pass $L/r$REEVAL/eval/hum.jsonl $L/r$REEVAL/eval/chk.jsonl
  evalrun $L/r$REEVAL/eval K-r$((REEVAL - 1)) $((800 + REEVAL)) & }
E=$L/final_r$last/eval; mkdir -p $E
gen e$last rl_k$last 0
waitf gen_ke$last.done "$B/comb_ke$last.log $B/geneval_ke$last.log"
cp $B/eval_ke$last.json $E/gen.json && evalrun $E K-r$last 899
wait
log "ALL ROUNDS DONE (last policy K-r$last)"
