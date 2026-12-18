#!/bin/bash
# 2026-12-15 (user: penalise copying, errors, meaning loss, every anti-human-likeness): replace the E3C30/E5C40 tests by P1/P2.
# Options name:HW:EW:COPYW:MW; rows from the line-F round-1 scores (no Sol calls).
cd /root/work/rl && rm -rf gt_tE3C30 gt_tE5C40 rl_tE3C30 rl_tE5C40 rows_tE3C30.jsonl rows_tE5C40.jsonl
echo "$(date +%H:%M) test: E3C30/E5C40 cancelled (user: penalise meaning loss too; replaced by P1/P2)" >> /root/work/hz/data/rl/F/status.txt
cd /root/work/hz/data/rl/F && rm -rf tE3C30 tE5C40
for o in P1:2:3:50:10 P2:3:4:70:12; do
  IFS=: read n hw ew cw mw <<< "$o"
  mkdir -p t$n && cp r1/{samples.json,abs_in.json,hum.jsonl,chk.jsonl} t$n/
  (cd /root/work/hz && HW=$hw EW=$ew COPYW=$cw MW=$mw DECOPY=0 python3 scripts/rl_list.py rows data/rl/F/t$n)
done
df -h /root | tail -1
