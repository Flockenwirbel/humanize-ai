#!/bin/bash
# 2026-12-15 C2 (user: "I need solution"): the student stays anchored to the draft (training-draft outputs share 0.46 with the
# draft, 0.26 with their target; target-draft 0.30). Same clean data, stronger pull: LR 3e-4, 6 epochs, r32, MASKCOPY 6;
# eval30 x 4 at epochs 2/4/6 (generation only). Runs ON paratera 1; score an epoch with scripts/score_eval30.sh.
source /root/work/venv2/bin/activate
export PYTHONPATH=/root/work/hz
cd /root/work/rl
S=c2.status
MODEL=/root/work/models/Qwen3-4B LR=3e-4 EPOCHS=6 RANK=32 ACCUM=8 MASKCOPY=6 NO_FINAL=1 SAVE_EVERY=2 \
  python -m humanize.train.sft /root/work/hz/data/sft_gemini/clean1/train.jsonl /root/work/hz/data/sft_gemini/clean1/val.jsonl c2 > c2_train.log 2>&1 \
  || { echo "FAIL train" >> $S; exit 1; }
for e in 2 4 6; do
  N=4 TEMP=0.7 python -m humanize.writer.gen eval30.json ev_c2_ep$e.json c2e$e c2/adapter_ep$e > gen_c2_ep$e.log 2>&1 || { echo "FAIL gen ep$e" >> $S; exit 1; }
  N=2 TEMP=0.7 python -m humanize.writer.gen c1_train40.json tr_c2_ep$e.json c2e$e c2/adapter_ep$e > gentr_c2_ep$e.log 2>&1 || { echo "FAIL gentr ep$e" >> $S; exit 1; }
done
echo DONE >> $S
