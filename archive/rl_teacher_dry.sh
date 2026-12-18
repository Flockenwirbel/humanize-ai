#!/bin/bash
# Dry test of the teacher-guided path (no Sol calls): prompts with TEACHER, teacher samples "T", gate, listin, rows.
cd /root/work/hz
D=data/rl/H/dry; rm -rf $D; mkdir -p $D
TEACHER=data/rl/teacher.json python3 scripts/rl_round.py prompts H 2 $D && python3 -c "
import json; p=json.load(open('$D/prompts.json')); t=json.load(open('data/rl/teacher.json'))
print('prompts', len(p), 'all with teacher', all(x['source_id'] in t for x in p), 'essay', sum(x['register']=='essay' for x in p))"
cp data/rl/F/r1/samples.json $D/samples.json
python3 - $D/samples.json data/rl/teacher.json <<'E'
import json, sys
S, tk = json.load(open(sys.argv[1], encoding="utf-8")), json.load(open(sys.argv[2], encoding="utf-8"))
seen = {}
for s in S:
    seen.setdefault(s["source_id"], s["register"])
S += [{"arm": "teacher", "sample": "T", "source_id": i, "register": r, "text": tk[i], "finish": "stop"} for i, r in seen.items() if i in tk]
json.dump(S, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
print("samples with teacher", len(S))
E
python3 scripts/dpo_pairs.py gate $D/samples.json $D
python3 -c "
import json; a=json.load(open('$D/abs_in.json')); print('teacher passing gate', sum(x['id'].endswith('|T') for x in a))"
python3 scripts/rl_list.py listin $D
cp data/rl/F/r1/hum.jsonl data/rl/F/r1/chk.jsonl $D/
HW=2 EW=3 COPYW=50 MW=10 DECOPY=0 python3 scripts/rl_list.py rows $D
rm -rf $D
