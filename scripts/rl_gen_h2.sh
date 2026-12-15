#!/bin/bash
# 2026-12-15 (user: "use my subscription"): box side of the H-r2 eval = generation only; Sol scoring runs on the Mac (codex CLI).
cd /root/work/hz
L=data/rl/H; B=/root/work/rl
log() { echo "$(date +%H:%M) $*" >> $L/status.txt; }
until [ -f $B/train_h2.done ]; do grep -q -E 'Traceback|Killed|out of memory' $B/train_h2.log 2>/dev/null && { log "eval h2: training failed"; exit 1; }; sleep 60; done
while pgrep -f "^bash scripts/rl_loop_h.sh" > /dev/null; do sleep 30; done
cat > $B/gen_he2.sh <<EOF
source /root/work/venv2/bin/activate
cd $B
rm -rf comb && python dpo_train.py --combine s4r7m6_ep3 rl_h2 comb > comb_he2.log 2>&1
N=4 TEMP=0.7 python writer_gen.py eval30.json eval_he2.json evhe2 comb > geneval_he2.log 2>&1
touch gen_he2.done
EOF
rm -f $B/gen_he2.done; (setsid nohup bash $B/gen_he2.sh < /dev/null > /dev/null 2>&1 &)
log "eval h2: generating (SFT + rl_h2, eval30 x 4); scoring on the Mac (subscription)"
until [ -f $B/gen_he2.done ]; do sleep 60; done
E=$L/eval_h2; mkdir -p $E && cp $B/eval_he2.json $E/gen.json && python3 scripts/rl_list.py evalin $E > /dev/null && log "eval h2: generated (ready for Mac scoring)"
