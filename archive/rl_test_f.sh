#!/bin/bash
# Small-scale reward test (2026-12-15, user: "You can test in a small scale"): for each option, one GRPO round from the SFT student on
# the line-F round-1 scores (data/rl/F/t$OPT/grpo_rows.jsonl, no new Sol calls), eval30 x 4 generation, then side-by-side scoring vs
# the SFT student (8 rotated passes x {human, check}) -> data/rl/F/t$OPT/eval/{hum,chk}.jsonl. Runs on the box.
cd /root/work/hz
export ROOT=/root/work/hz CODEX_MODEL=gpt-6.2-sol SOL_BACKEND=api
B=/root/work/rl; L=data/rl/F; W=${LISTW:-25}
log() { echo "$(date +%H:%M) test: $*" >> $L/status.txt; }
for o in "$@"; do
  D=$L/t$o; cp $D/grpo_rows.jsonl $B/rows_t$o.jsonl
  ( source /root/work/venv2/bin/activate && cd $B && rm -rf gt_t$o rl_t$o &&
    BASE_ADAPTER=s4r7m6_ep3 MODEL=/root/work/models/Qwen3-4B LR=1e-5 EPOCHS=1 ACCUM=24 BETA=0.04 python grpo_train.py rows_t$o.jsonl gt_t$o > train_t$o.log 2>&1 &&
    mv gt_t$o/adapter_ep1 rl_t$o && rm -rf gt_t$o && rm -rf comb && python dpo_train.py --combine s4r7m6_ep3 rl_t$o comb > comb_t$o.log 2>&1 &&
    N=4 TEMP=0.7 python writer_gen.py eval30.json eval_t$o.json evt$o comb > geneval_t$o.log 2>&1 ) || { log "$o failed (see $B/*_t$o.log)"; continue; }
  log "$o trained + eval generated; $(tail -2 $B/train_t$o.log | head -1 | cut -c1-120)"
  mkdir -p $D/eval && cp $B/eval_t$o.json $D/eval/gen.json && python3 scripts/rl_list.py evalin $D/eval > /dev/null
  ( E=$D/eval; mkdir -p $E/pass
    for sweep in 1 2; do for r in 0 1 2 3 4 5 6 7; do
      SEED=200 ROT=$r WORKERS=$W python3 scripts/sol_list.py $E/ev_in.json $E/pass/h_$r.jsonl >> $L/sol.log 2>&1 &
      LIST_PROMPT=check SEED=200 ROT=$r WORKERS=$W python3 scripts/sol_list.py $E/ev_in.json $E/pass/c_$r.jsonl >> $L/sol.log 2>&1 &
    done; wait; done
    python3 scripts/rl_list.py agg $E/hum.jsonl human $E/pass/h_{0..7}.jsonl >> $L/sol.log
    python3 scripts/rl_list.py agg $E/chk.jsonl check $E/pass/c_{0..7}.jsonl >> $L/sol.log
    log "$o eval scored" ) &
done
wait
log "ALL TESTS DONE"
