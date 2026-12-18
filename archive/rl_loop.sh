#!/bin/bash
# Overnight GRPO loop (2026-12-14). usage: rl_loop.sh LINE HOST LR FIRST_ROUND LAST_ROUND
#   box dir /root/work/rl holds s4r7m6_ep3 (SFT student = KL reference) and rl_r{k-1} (RL adapter after round k-1).
# Round k: combine SFT + rl_r{k-1} -> sample 300 drafts x 6 (T 0.8) + eval30 x 4 (T 0.7) -> Sol abs / gist / error count on the
# samples -> rewards -> GRPO update (INIT_ADAPTER rl_r{k-1}) -> rl_r{k}; meanwhile eval30 x 4 of the round-k policy is scored
# (Sol twice, averaged; gist; errors) and checked against the stop rules (scripts/rl_round.py evalstats).
# Sol: SOL_BACKEND=auto (subscription; on its usage limit -> API after a 60-item quality check). Stops on the first failure.
LINE=$1; H=$2; LR=$3; K0=$4; K1=$5
# BOX=1 (2026-12-14, user: run without the Mac): controller runs on the GPU box itself; no ssh/scp; Sol via API only
# (the box cannot reach ChatGPT), python3 instead of uv.
cd ${ROOT:-/Users/fedor/Campus/RL/project/humanize-ai}
L=data/rl/$LINE; mkdir -p $L
B=/root/work/rl
S="ssh -o BatchMode=yes $H"; PY="uv run python"
export CODEX_MODEL=gpt-6.2-sol SOL_BACKEND=auto
[ "$BOX" = 1 ] && { S="bash -c"; PY=python3; export SOL_BACKEND=api; }
TB=${TRAIN_BACKEND:-auto}  # Sol backend for the training-sample scoring (eval scoring stays auto = subscription)
scpx() { if [ "$BOX" = 1 ]; then cp "${1#*:}" "${2#*:}"; else scp -o BatchMode=yes -q "$1" "$2"; fi; }
log() { echo "$(date +%H:%M) $*" >> $L/status.txt; }
die() { log "STOP: $*"; exit 1; }
conn() {  # one reconnect attempt with the stored password, then give up (never loop logins)
  [ "$BOX" = 1 ] && return 0
  ssh -O check $H 2>/dev/null && return 0
  acct=$([ $H = paratera2 ] && echo root2 || echo root)
  SSHPASS=$(security find-generic-password -s paratera-ssh -a $acct -w) timeout 30 sshpass -e ssh -o ControlMaster=yes -fN $H
  ssh -O check $H 2>/dev/null && { log "reconnected $H"; return 0; }
  die "ssh to $H lost and one reconnect failed"
}
waitbox() {  # file, logs
  until $S "test -f $B/$1" </dev/null; do
    $S "grep -h -q -E 'Traceback|Killed|out of memory|CUDA error' $2 2>/dev/null" </dev/null && die "box failure waiting for $1"
    sleep 120; conn
  done
}
apicheck() {  # once, when the subscription has run out: API vs the two subscription scores on 60 t07 items
  [ -f data/sol_api_fallback.flag ] || return 0
  mkdir data/rl/apicheck.lock 2>/dev/null || { until [ -f data/rl/apicheck.done ]; do sleep 30; done; grep -q FAIL data/rl/apicheck.done && die "API check failed"; return 0; }
  SOL_BACKEND=api WORKERS=30 uv run python scripts/codex_absolute.py data/rl/t07re2_in.json data/rl/apicheck.jsonl >/dev/null 2>&1
  r=$(python3 - <<'E'
import json,statistics as st
f=lambda p:{json.loads(l)['id']:json.loads(l)['score'] for l in open(p)}
a=f('data/rl/apicheck.jsonl'); s1=f('data/cnt2/abs.jsonl'); s2=f('data/rl/t07re2.jsonl')
k=[i for i in a if i in s1 and i in s2]
c=st.correlation([a[i] for i in k],[(s1[i]+s2[i])/2 for i in k]); cs=st.correlation([s1[i] for i in k],[s2[i] for i in k])
print(f"n {len(k)} api~sub {c:.2f} sub~sub {cs:.2f} means {st.mean(a[i] for i in k):.2f} {st.mean((s1[i]+s2[i])/2 for i in k):.2f} {'OK' if c>=0.5 else 'FAIL'}")
E
)
  echo "$r" > data/rl/apicheck.done; log "API check: $r"
  echo "$r" | grep -q FAIL && die "API check failed"
}
sol() {  # script, in, out, workers, [extra env]  -- two passes (second fills failures)
  for p in 1 2; do env $5 WORKERS=$4 $PY scripts/$1 $2 $3 >> $L/sol.log 2>&1; apicheck; done
}
tsol() {  # script, dir, name, out, workers, [extra env] -- training-sample scoring; TB=mix: half the drafts on the subscription, half on the API
  if [ "$TB" = mix ]; then
    python3 scripts/rl_round.py split $2 $3 >> $L/sol.log
    sol $1 $2/$3_s.json $2/$4 $5 "$6 SOL_BACKEND=auto" & sol $1 $2/$3_a.json $2/$4 $5 "$6 SOL_BACKEND=api" & wait
  else
    sol $1 $2/$3.json $2/$4 $5 "$6 SOL_BACKEND=$TB"
  fi
}
evalscore() {  # dir
  E=$1
  [ "$k" = "${NOEVAL_K:-0}" ] && return 0  # policy already evaluated elsewhere (saves subscription calls)
  sol codex_absolute.py $E/a.json $E/abs1.jsonl ${SOLEW:-12} &
  sol codex_absolute.py $E/a.json $E/abs2.jsonl ${SOLEW:-12} &
  sol codex_meaning.py $E/p.json $E/gist.jsonl ${SOLEW:-12} MODE=gist &
  sol sol_count.py $E/p.json $E/cnt.jsonl ${SOLEW:-12} &
  wait
  python3 scripts/rl_round.py evalstats $E $LINE-r$((k-1)) $L/curve.jsonl >> $L/status.txt; rc=$?
  [ $rc = 3 ] && touch $L/STOP
  return 0
}

for k in $(seq $K0 $K1); do
  [ -f $L/STOP ] && die "stop rule fired on the last eval (see curve.jsonl)"
  D=$L/r$k; mkdir -p $D
  if [ "$k" = "${SKIPGEN_K:-0}" ]; then log "r$k: controller restarted; waiting for the running generation"; else
  python3 scripts/rl_round.py prompts $LINE $k $D > /dev/null
  conn; scpx $D/prompts.json $H:$B/prompts_r$k.json || die "scp prompts"
  $S "cd $B && cat > gen_r$k.sh <<EOF
source /root/work/venv2/bin/activate
cd $B
rm -rf comb && python dpo_train.py --combine s4r7m6_ep3 rl_r$((k-1)) comb > comb_r$k.log 2>&1
N=6 TEMP=0.8 python writer_gen.py prompts_r$k.json samples_r$k.json r$k comb > gen_r$k.log 2>&1
N=4 TEMP=0.7 python writer_gen.py eval30.json eval_r$k.json ev$k comb > geneval_r$k.log 2>&1
touch gen_r$k.done
EOF
nohup bash gen_r$k.sh </dev/null >/dev/null 2>&1 &" </dev/null
  log "r$k: generating (policy = SFT + rl_r$((k-1)))"; fi
  waitbox gen_r$k.done "$B/comb_r$k.log $B/gen_r$k.log $B/geneval_r$k.log"
  scpx $H:$B/samples_r$k.json $D/samples.json || die "scp samples"
  mkdir -p $D/eval; scpx $H:$B/eval_r$k.json $D/eval/gen.json || die "scp eval"
  python3 scripts/rl_round.py evalprep $D/eval > /dev/null
  log "r$k: gate $(python3 scripts/dpo_pairs.py gate $D/samples.json $D)"
  tsol codex_absolute.py $D abs_in abs.jsonl ${SOLW:-96}
  log "r$k: abs $(wc -l < $D/abs.jsonl); $(python3 scripts/dpo_pairs.py gist $D); $(python3 scripts/dpo_pairs.py cnt $D)"
  python3 -c "import json;n=len(json.load(open('$D/abs_in.json')));s={json.loads(l)['id'] for l in open('$D/abs.jsonl')};exit(len(s)<0.8*n)" 2>/dev/null || die "Sol scored under 80% of r$k samples (see $L/sol.log)"
  # GIST_ALL + CNT_ALL: both cover every scored sample, so they run at the same time
  tsol codex_meaning.py $D gist_in gist.jsonl ${SOLW:-96} MODE=gist & tsol sol_count.py $D cnt_in cnt.jsonl ${SOLW:-96} & wait
  log "r$k: gist $(wc -l < $D/gist.jsonl); cnt $(wc -l < $D/cnt.jsonl)"
  log "r$k: $(python3 scripts/rl_round.py rows $D)"
  conn; scpx $D/grpo_rows.jsonl $H:$B/rows_r$k.jsonl || die "scp rows"
  $S "cd $B && cat > train_r$k.sh <<EOF
source /root/work/venv2/bin/activate
cd $B
BASE_ADAPTER=s4r7m6_ep3 INIT_ADAPTER=rl_r$((k-1)) MODEL=/root/work/models/Qwen3-4B LR=$LR EPOCHS=1 ACCUM=24 BETA=0.04 python grpo_train.py rows_r$k.jsonl gt_r$k > train_r$k.log 2>&1
mv gt_r$k/adapter_ep1 rl_r$k && cp gt_r$k/log.jsonl rl_r$k/train_log.jsonl && rm -rf gt_r$k samples_r$k.json
touch train_r$k.done
EOF
nohup bash train_r$k.sh </dev/null >/dev/null 2>&1 &" </dev/null
  log "r$k: training (LR $LR)"
  evalscore $D/eval &   # eval of the policy that sampled this round = after round k-1
  waitbox train_r$k.done "$B/train_r$k.log"
  log "r$k: trained; $($S "tail -2 $B/rl_r$k/train_log.jsonl | head -1" </dev/null)"
  wait
  log "r$k: eval of r$((k-1)) $(tail -1 $L/curve.jsonl)"
  [ $k -ge 4 ] && $S "rm -rf $B/rl_r$((k-3))" </dev/null  # keep the last three RL adapters on the box
done
log "ALL ROUNDS DONE"
