#!/bin/bash
# Score any eval30 generation (writer/gen.py format: 4 rewrites per eval draft) against the s4r7m6 rewrites in the same run:
# side-by-side 8 + 8 passes (human; meaning + grammar/word), single-text Sol x 2 for both; one line in OUT/curve.jsonl
# (usable, means, 95 % ranges vs s4r7m6). Used for C2 epochs and the proposal arms (draft, humanizer). Runs ON paratera 1.
# usage: bash scripts/score_eval30.sh GEN.json OUT_DIR LABEL [SEED]     e.g. GEN=/root/work/rl/ev_c2_ep4.json OUT=data/rl/C2e4
GEN=$1; L=$2; LABEL=$3; SEED=${4:-601}
source "$(dirname "$0")/lib.sh"
E=$L/eval
mkdir -p $L; rm -rf $E; mkdir -p $E
cp $GEN $E/gen.json || die "$LABEL: no generation at $GEN"
log "$LABEL: scoring (API, reasoned answers only)"
evalrun $E $LABEL $SEED
log "$LABEL: DONE"
