#!/bin/bash
# Line L GRPO loop (2026-12-16, user approved idea #4 "self-adjusting weights"). Copy of loop_k2.sh with:
# - start policy = K-r8 (rl_k8 copied to rl_l0; base still C2 ep4), training drafts = line K's blocks for rounds 11.. (fresh);
# - every round, after Sol scores that round's samples and before training, the mistake weight EW and the meaning weight MW move
#   toward s4r7m6's level: the round's mean grammar/word below GW_T (8.1) -> EW x STEP, above -> EW / STEP; same for meaning vs
#   M_T (0.86) and MW. Bounds EW [EW_MIN, EW_MAX], MW [MW_MIN, MW_MAX]. Weights logged to data/rl/L/weights.txt;
# - all generation on paratera 1 (paratera2 runs idea #5 meanwhile). Sol only (API).
# usage: HW=2 EW=3 MW=10 COPYW=10 DECOPY=0 bash scripts/rl/loop_l.sh FIRST_ROUND LAST_ROUND
K0=$1; K1=$2
L=data/rl/L
source "$(dirname "$0")/../lib.sh"
export STOP_MODE=fatal
export EXCLUDE=${EXCLUDE:-data/sft_gemini/clean1/train.jsonl,data/sft_gemini/clean1/val.jsonl}
LR=${LR:-1e-5}; START=${START:-c2/adapter_ep4}
GW_T=${GW_T:-8.1}; M_T=${M_T:-0.86}; STEP=${STEP:-1.5}
EW_MIN=${EW_MIN:-1.5}; EW_MAX=${EW_MAX:-12}; MW_MIN=${MW_MIN:-5}; MW_MAX=${MW_MAX:-40}
mkdir -p $L
gen() {  # tag, policy (rl_lN), with_samples(1/0)
  cat > $B/gen_l$1.sh <<EOF
$(boxenv)
rm -rf comb && python -m humanize.train.dpo --combine $START $2 comb > comb_l$1.log 2>&1
$( [ $3 = 1 ] && echo "N=6 TEMP=0.8 python -m humanize.writer.gen prompts_l$1.json samples_l$1.json l$1 comb > gen_l$1.log 2>&1" )
N=4 TEMP=0.7 python -m humanize.writer.gen eval30.json eval_l$1.json evl$1 comb > geneval_l$1.log 2>&1
touch gen_l$1.done
EOF
  rm -f $B/gen_l$1.done
  (setsid nohup bash $B/gen_l$1.sh < /dev/null > /dev/null 2>&1 &)
}
adapt() {  # dir -> updates EW, MW from the round's own samples (chk.jsonl: gw, m per sample)
  read EW MW GW M <<< "$(python3 - $1 $EW $MW <<P
import json, sys
d, ew, mw = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
C = [json.loads(l) for l in open(f"{d}/chk.jsonl")]
gw = sum(c["gw"] for c in C) / len(C); m = sum(c["m"] for c in C) / len(C)
ew = ew * $STEP if gw < $GW_T else ew / $STEP
mw = mw * $STEP if m < $M_T else mw / $STEP
ew = min(max(ew, $EW_MIN), $EW_MAX); mw = min(max(mw, $MW_MIN), $MW_MAX)
print(round(ew, 3), round(mw, 3), round(gw, 3), round(m, 3))
P
)"
  export EW MW
  echo "$(date +%H:%M) r$k gw $GW m $M -> EW $EW MW $MW" >> $L/weights.txt
}
[ $K0 = 1 ] && { [ -d $B/rl_l0 ] || cp -r $B/rl_k8 $B/rl_l0; } || waitf train_l$((K0 - 1)).done "$B/train_l$((K0 - 1)).log"
log "start rounds $K0-$K1: HW $HW EW $EW MW $MW COPYW $COPYW; targets gw $GW_T m $M_T step $STEP"

last=$((K0 - 1))
for k in $(seq $K0 $K1); do
  [ -f $L/STOP ] && die "fatal stop rule fired on the last eval (see curve.jsonl)"
  D=$L/r$k; mkdir -p $D
  $PY.rl.rounds prompts K $((10 + k)) $D > /dev/null && cp $D/prompts.json $B/prompts_l$k.json || die "prompts"
  pol=rl_l$((k - 1))
  if [ -f $B/gen_l$k.done ] && [ -f $B/samples_l$k.json ]; then  # resume after a Sol outage: samples kept, scored passes completed
    log "r$k: resume (samples and eval rewrites already written; EW $EW MW $MW)"
  else
    gen $k $pol 1
    log "r$k: generating (policy = $pol)"
  fi
  waitf gen_l$k.done "$B/comb_l$k.log $B/gen_l$k.log $B/geneval_l$k.log"
  cp $B/samples_l$k.json $D/samples.json || die "samples"
  mkdir -p $D/eval && cp $B/eval_l$k.json $D/eval/gen.json || die "eval gen"
  log "r$k: gate $($PY.rl.gate gate $D/samples.json $D); $($PY.rl.listwise listin $D)"
  listscore $D $D/list_in.json ${HP:-6} 4 $((900 + k))
  adapt $D
  log "r$k: weights EW $EW MW $MW (round gw $GW, meaning $M); $($PY.rl.listwise rows $D)"
  cp $D/grpo_rows.jsonl $B/rows_l$k.jsonl
  rm -f $B/train_l$k.done
  cat > $B/train_l$k.sh <<EOF
$(boxenv)
BASE_ADAPTER=$START INIT_ADAPTER=rl_l$((k - 1)) MODEL=/root/work/models/Qwen3-4B LR=$LR EPOCHS=1 ACCUM=24 BETA=0.04 python -m humanize.train.grpo rows_l$k.jsonl gtl_$k > train_l$k.log 2>&1
mv gtl_$k/adapter_ep1 rl_l$k && cp gtl_$k/log.jsonl rl_l$k/train_log.jsonl && rm -rf gtl_$k samples_l$k.json && touch train_l$k.done
EOF
  (setsid nohup bash $B/train_l$k.sh < /dev/null > /dev/null 2>&1 &)
  log "r$k: training (LR $LR)"
  evalrun $D/eval L-r$((k - 1)) $((950 + k)) &
  waitf train_l$k.done "$B/train_l$k.log"
  log "r$k: trained; $(tail -2 $B/rl_l$k/train_log.jsonl | head -1)"
  wait
  log "r$k: eval of L-r$((k - 1)) $(tail -1 $L/curve.jsonl)"
  last=$k
  [ $k -ge 3 ] && rm -rf $B/rl_l$((k - 2))
done
[ -f $L/STOP ] && die "fatal stop rule fired on the last eval (see curve.jsonl)"
E=$L/final_r$last/eval; mkdir -p $E
gen e$last rl_l$last 0
waitf gen_le$last.done "$B/comb_le$last.log $B/geneval_le$last.log"
cp $B/eval_le$last.json $E/gen.json && evalrun $E L-r$last 999
wait
log "ALL ROUNDS DONE (last policy L-r$last)"
