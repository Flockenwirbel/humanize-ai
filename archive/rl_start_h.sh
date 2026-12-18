#!/bin/bash
# 2026-12-15 (user: "why do we still need those students without teachers"): the P1 no-teacher round (H-r1: single-text Sol 4.65 vs
# SFT 5.12, reasoned answers, same time) and the teacher round built on it are set aside (data/rl/H_p1; adapters backed up to the Mac
# as rl_hp1/rl_hp2). Line H restarts from the SFT student: teacher-guided from round 1, P1 reward weights, API only.
cd /root/work/hz
B=/root/work/rl
[ -d data/rl/H_p1 ] || mv data/rl/H data/rl/H_p1
rm -rf $B/rl_h1 $B/rl_h2 $B/gt_h* $B/rows_h*.jsonl $B/samples_h*.json $B/*_h*.done
mkdir -p data/rl/H
echo "$(date +%H:%M) H restart: teacher-guided from the SFT student (round 1 samples from SFT, fresh LoRA); HW 2 EW 3 COPYW 50 MW 10; human passes 7; evals score SFT single-text in the same run" >> data/rl/H/status.txt
TEACHER=data/rl/teacher.json HP=7 HW=2 EW=3 COPYW=50 MW=10 DECOPY=0 bash scripts/rl_loop_h.sh 1 10
