#!/bin/bash
# 2026-12-15 clean-data SFT test (user: rebuild SFT data; "notice me when you built up the SFT data"). Runs ON paratera 1.
# Train 4B LoRA on data/sft_gemini/clean1 with the s4r7m6 recipe (r32, LR 1e-4, ACCUM 8, 3 epochs, MASKCOPY 6), then eval30 x 4
# (T 0.7) from adapter_ep3 and score it against the SFT student s4r7m6 in the same run: side-by-side 8+8 passes, single-text
# Sol x 2 for both (reasoned answers only). Pre-registered: better only if single-text Sol higher with the 95 % range above 0 and
# meaning not lower.
cd /root/work/hz
export ROOT=/root/work/hz CODEX_MODEL=gpt-6.2-sol SOL_BACKEND=api
L=data/rl/C1; B=/root/work/rl; W=25
mkdir -p $L
log() { echo "$(date +%H:%M) $*" >> $L/status.txt; }
fail() { log "C1: FAILED $*"; exit 1; }
cat > $B/c1_train.sh <<EOF
source /root/work/venv2/bin/activate
cd $B
MODEL=/root/work/models/Qwen3-4B LR=1e-4 EPOCHS=3 RANK=32 ACCUM=8 MASKCOPY=6 NO_FINAL=1 python sft_train.py /root/work/hz/data/sft_gemini/clean1/train.jsonl /root/work/hz/data/sft_gemini/clean1/val.jsonl c1 > c1_train.log 2>&1 && \
N=4 TEMP=0.7 python writer_gen.py eval30.json eval_c1.json evc1 c1/adapter_ep3 > geneval_c1.log 2>&1 && touch c1.done
EOF
rm -f $B/c1.done; (setsid nohup bash $B/c1_train.sh < /dev/null > /dev/null 2>&1 &)
log "C1: training (clean1 train $(wc -l < data/sft_gemini/clean1/train.jsonl) pairs, s4r7m6 recipe), then eval30 x 4"
until [ -f $B/c1.done ]; do
  grep -h -q -E 'Traceback|Killed|out of memory|CUDA error|No space' $B/c1_train.log $B/geneval_c1.log 2>/dev/null && fail "on the box (see $B/c1_train.log, geneval_c1.log)"
  pgrep -f "c1_train.sh" > /dev/null || [ -f $B/c1.done ] || fail "box job ended without c1.done"
  sleep 60
done
log "C1: trained and generated; $(grep -h val $B/c1_train.log | tail -1 | cut -c1-200)"
E=$L/eval; rm -rf $E; mkdir -p $E/pass && cp $B/eval_c1.json $E/gen.json || fail "no generation"
python3 scripts/rl_list.py evalin $E > /dev/null
python3 - $E <<'P'
import json, sys
e = sys.argv[1]
ev = json.load(open(f"{e}/ev_in.json", encoding="utf-8"))
s = [{"id": "t07|" + x["id"].split("|")[0] + "|" + x["id"].split("|")[1][1:], "register": x["register"], "text": x["new"]}
     for x in ev if x["id"].split("|")[1][0] == "S"]
json.dump(s, open(f"{e}/s.json", "w", encoding="utf-8"), ensure_ascii=False)
P
log "C1: scoring (API, reasoned answers only)"
for sweep in 1 2; do
  for r in 0 1 2 3 4 5 6 7; do
    SEED=501 ROT=$r WORKERS=$W python3 scripts/sol_list.py $E/ev_in.json $E/pass/h_$r.jsonl >> $L/sol.log 2>&1 &
    LIST_PROMPT=check SEED=501 ROT=$r WORKERS=$W python3 scripts/sol_list.py $E/ev_in.json $E/pass/c_$r.jsonl >> $L/sol.log 2>&1 &
  done
  for p in 1 2; do
    WORKERS=30 python3 scripts/codex_absolute.py $E/a.json $E/abs$p.jsonl >> $L/sol.log 2>&1 &
    WORKERS=30 python3 scripts/codex_absolute.py $E/s.json $E/abs_s$p.jsonl >> $L/sol.log 2>&1 &
  done
  wait
done
python3 scripts/rl_list.py agg $E/hum.jsonl human $E/pass/h_{0..7}.jsonl >> $L/sol.log
python3 scripts/rl_list.py agg $E/chk.jsonl check $E/pass/c_{0..7}.jsonl >> $L/sol.log
python3 scripts/rl_list.py evalstats $E C1 $L/curve.jsonl >> $L/status.txt
log "C1: DONE"
