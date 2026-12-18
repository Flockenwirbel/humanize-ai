#!/bin/bash
# Shared functions of the box jobs (GRPO loops, SFT scoring). Source it after setting L (the run's data dir, relative to HZ).
# Runs ON paratera 1: HZ = repo mirror, B = GPU work dir (adapters, prompt/sample files), VENV = the vLLM/torch env.
# Python steps run as `python -m humanize...` with PYTHONPATH=$HZ; the GPU steps run from $B so adapter paths stay relative.
HZ=${HZ:-/root/work/hz}; B=${B:-/root/work/rl}; VENV=${VENV:-/root/work/venv2}; W=${LISTW:-25}
export ROOT=$HZ PYTHONPATH=$HZ CODEX_MODEL=${CODEX_MODEL:-gpt-6.2-sol} SOL_BACKEND=${SOL_BACKEND:-api}
cd $HZ
PY="python3 -m humanize"

log() { echo "$(date +%H:%M) $*" >> $L/status.txt; }
die() { log "STOP: $*"; exit 1; }

waitf() {  # marker (in $B), logs to watch: wait until the marker exists; stop on a box failure in the logs
  until [ -f $B/$1 ]; do
    grep -h -q -E 'Traceback|Killed|out of memory|CUDA error|No space' $2 2>/dev/null && die "box failure waiting for $1"
    sleep 60
  done
}

boxenv() {  # first lines of every generated GPU job script: the env, PYTHONPATH and cwd $B
  printf 'source %s/bin/activate\nexport PYTHONPATH=%s\ncd %s\n' $VENV $HZ $B
}

listscore() {  # dir, input, human passes, check passes, seed -> dir/hum.jsonl, dir/chk.jsonl (two sweeps; the second fills failed calls)
  local d=$1 in=$2 nh=$3 nc=$4 sd=$5
  mkdir -p $d/pass
  for sweep in 1 2; do
    for r in $(seq 0 $((nh - 1))); do
      SEED=$sd ROT=$r WORKERS=$W $PY.judge.side $in $d/pass/h_$r.jsonl >> $L/sol.log 2>&1 &
    done
    for r in $(seq 0 $((nc - 1))); do
      LIST_PROMPT=check SEED=$sd ROT=$r WORKERS=$W $PY.judge.side $in $d/pass/c_$r.jsonl >> $L/sol.log 2>&1 &
    done
    wait
  done
  $PY.rl.listwise agg $d/hum.jsonl human $(for r in $(seq 0 $((nh - 1))); do echo $d/pass/h_$r.jsonl; done) >> $L/sol.log
  $PY.rl.listwise agg $d/chk.jsonl check $(for r in $(seq 0 $((nc - 1))); do echo $d/pass/c_$r.jsonl; done) >> $L/sol.log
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

evalrun() {  # dir (with gen.json), label, seed -> one curve line in $L/curve.jsonl; touches $L/STOP when a stop rule fires
  # eval30 x 4 policy rewrites ("M") vs the s4r7m6 rewrites ("S") in the same run: side by side 8 + 8 passes, single-text Sol x 2 each
  local e=$1
  $PY.rl.listwise evalin $e > /dev/null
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
      WORKERS=30 $PY.judge.single $e/a.json $e/abs$p.jsonl >> $L/sol.log 2>&1 &
      WORKERS=30 $PY.judge.single $e/s.json $e/abs_s$p.jsonl >> $L/sol.log 2>&1 &
    done
    wait
  done
  $PY.rl.listwise evalstats $e $2 $L/curve.jsonl >> $L/status.txt; [ $? = 3 ] && touch $L/STOP
  return 0
}
