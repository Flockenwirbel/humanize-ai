"""Overnight filtered-SFT rounds (2026-12-10, user: "Run overnight. Set a goal").
GOAL on the 40 eval drafts x 4, no ban at inference: content pass >= 90% and filter pass (copy <= 0.6) >= 60%.
Round r: best adapter so far + n-gram ban (NOCOPY) -> rewrites of the 600 training drafts -> prefilter (copy <= 0.3, habits,
guards) -> DeepSeek fact check -> pairs passing the filter, added to all earlier pairs -> train from v1 ep2 -> eval -> select.
Stops on: goal met, DeepSeek 403 / limit, box error, lost ssh after one re-login attempt, or MAX_ROUNDS.
usage: uv run python scripts/overnight.py   (log: data/overnight/log.md)
"""

import json
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
OV = ROOT / "data/overnight"
OV.mkdir(parents=True, exist_ok=True)
GOAL_CONTENT, GOAL_PASS = 0.90, 0.60
MAX_ROUNDS = int(os.environ.get("MAX_ROUNDS", 3))
NOCOPY = int(os.environ.get("NOCOPY", 10))
CHECK_MAX_MIN = int(os.environ.get("CHECK_MAX_MIN", 75))  # time cap for one training-pool fact check
W = "/root/work"


def log(s):
    line = f"- {time.strftime('%m-%d %H:%M')} {s}"
    print(line, flush=True)
    with open(OV / "log.md", "a") as f:
        f.write(line + "\n")


def stop(why):
    log(f"STOP: {why}")
    sys.exit(1)


def master():
    if subprocess.run(["ssh", "-O", "check", "paratera"], capture_output=True).returncode == 0:
        return
    pw = subprocess.run(
        ["security", "find-generic-password", "-s", "paratera-ssh", "-a", "root", "-w"], capture_output=True, text=True
    ).stdout.strip()
    r = subprocess.run(
        ["sshpass", "-e", "ssh", "-fN", "paratera"], env=dict(os.environ, SSHPASS=pw), capture_output=True
    )
    if r.returncode != 0 or subprocess.run(["ssh", "-O", "check", "paratera"], capture_output=True).returncode != 0:
        stop("ssh master lost and one re-login failed")
    log("ssh master re-opened (one login)")


def sh(cmd, check=True):
    master()
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "paratera", cmd], capture_output=True, text=True)
    if check and r.returncode != 0:
        stop(f"box command failed: {cmd[:80]} | {r.stderr[-300:]}")
    return r.stdout


def scp(a, b):
    master()
    if subprocess.run(["scp", "-q", a, b]).returncode != 0:
        stop(f"scp failed {a} -> {b}")


def box_job(name, script):
    """run a bash script on the box in the background; wait for ALLDONE; stop on Traceback."""
    sh(
        f"cd {W} && cat > {name}.sh <<'EOF'\nset -e\ncd scripts\n{script}\necho ALLDONE\nEOF\n(nohup bash {name}.sh > {name}.log 2>&1 < /dev/null &); echo ok"
    )
    while True:
        time.sleep(120)
        out = sh(f"tail -c 3000 {W}/{name}.log", check=False)
        if "ALLDONE" in out:
            return
        if "Traceback" in out or "Error:" in out:
            stop(f"box job {name} error: {out[-400:]}")
        if not sh(f"pgrep -f '[b]ash {name}.sh' || true", check=False).strip():
            stop(f"box job {name} ended without ALLDONE: {out[-300:]}")


def fact_check(drafts, files, cap_min=None):
    logf = OV / f"check_{int(time.time())}.log"
    p = subprocess.Popen(
        ["uv", "run", "python", "scripts/fact_check.py", "check", drafts] + files,
        env=dict(os.environ, SAMPLES="4", WORKERS="30"),
        stdout=open(logf, "w"),
        stderr=subprocess.STDOUT,
    )
    t0 = time.time()
    while p.poll() is None:
        time.sleep(30)
        txt = logf.read_text(errors="ignore")
        if "HTTP 403" in txt or "用量上限" in txt:
            p.kill()
            stop("DeepSeek usage limit (403)")
        if cap_min and time.time() - t0 > cap_min * 60:
            p.kill()
            log(f"fact check capped at {cap_min} min")
            break


def run_filter(gen_glob, out, copy):
    r = subprocess.run(
        ["uv", "run", "python", "scripts/filter_sft.py"],
        env=dict(os.environ, GEN=gen_glob, OUT=out, COPY=str(copy)),
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        stop(f"filter failed: {r.stderr[-300:]}")
    return json.load(open(out))


def evaluate(tag, arms_files):
    """arms_files: {arm: local scored file}. Returns {arm: metrics}."""
    fact_check("data/facts/drafts40.json", list(arms_files.values()))
    F = run_filter(f"data/facts/gen/ov_{tag}_*.json", str(OV / f"filter_{tag}.json"), 0.6)
    res = {}
    for a in arms_files:
        v = [x for x in F if x["arm"] == a]
        if not v:
            continue
        ok = lambda c: [x for x in v if x["content"] and x["habit_ok"] and x["guards"] and x["copy"] <= c]
        res[a] = {
            "n": len(v),
            "content": st.mean(x["content"] for x in v),
            "copy": st.mean(x["copy"] for x in v),
            "habits": st.mean(x["habit_ok"] for x in v),
            "pass06": len(ok(0.6)) / len(v),
            "pass03": len(ok(0.3)) / len(v),
            "drafts03": len({x["source_id"] for x in ok(0.3)}),
        }
        m = res[a]
        log(
            f"eval {a}: n {m['n']} content {m['content']:.0%} copy {m['copy']:.2f} habits {m['habits']:.0%} "
            f"pass@0.6 {m['pass06']:.0%} pass@0.3 {m['pass03']:.0%} ({m['drafts03']} drafts)"
        )
    return res


def gen_eval(tag, adapters):
    """adapters: {arm: box adapter dir}; generates eval40 x 4 without ban, fetches, returns {arm: local file}."""
    lines = [
        f"MODEL={W}/models/Qwen3-4B N=4 ../venv2/bin/python writer_gen.py ../data/drafts40.json ../data/ov_{tag}_{a}.json {a} {d}"
        for a, d in adapters.items()
    ]
    box_job(f"ov_eval_{tag}", "\n".join(lines))
    files = {}
    for a in adapters:
        loc = f"data/facts/gen/ov_{tag}_{a}.json"
        scp(f"paratera:{W}/data/ov_{tag}_{a}.json", loc)
        files[a] = loc
    return files


def main():
    log(
        f"START goal: content >= {GOAL_CONTENT:.0%} and filter pass@0.6 >= {GOAL_PASS:.0%} (eval 40 x 4, no ban); NOCOPY {NOCOPY}"
    )
    # round 2b (4 epochs, already training on the box): wait, evaluate ep3/ep4 against round-2 ep2
    while "ALLDONE" not in sh(f"tail -c 2000 {W}/train_f2b.log", check=False):
        if "Traceback" in sh(f"tail -c 3000 {W}/train_f2b.log", check=False):
            stop("train_f2b error")
        time.sleep(120)
    for e in (3, 4):
        scp(f"paratera:{W}/data/eval_f2be{e}.json", f"data/facts/gen/ov_r2b_F2BE{e}.json")
    res = evaluate("r2b", {"F2BE3": "data/facts/gen/ov_r2b_F2BE3.json", "F2BE4": "data/facts/gen/ov_r2b_F2BE4.json"})
    cands = {"F2E2": ({"content": 0.94, "pass06": 0.40}, f"{W}/f2/adapter_ep2", 2)}
    for a, e in (("F2BE3", 3), ("F2BE4", 4)):
        if a in res:
            cands[a] = (res[a], f"{W}/f2b/adapter_ep{e}", e)

    def pick(c):
        ok = {a: v for a, v in c.items() if v[0]["content"] >= GOAL_CONTENT} or c
        return max(ok, key=lambda a: ok[a][0]["pass06"])

    best = pick(cands)
    epochs = cands[best][2]
    log(f"best so far {best} (pass@0.6 {cands[best][0]['pass06']:.0%}); training epochs for next rounds = {epochs}")
    pairs = [json.loads(l) for l in open("data/sft/train_f2.jsonl", encoding="utf-8")]
    for r in range(3, 3 + MAX_ROUNDS):
        m = cands[best][0]
        if m["content"] >= GOAL_CONTENT and m["pass06"] >= GOAL_PASS:
            log(f"GOAL MET by {best}: content {m['content']:.0%}, pass@0.6 {m['pass06']:.0%}")
            break
        log(f"round {r}: pool from {best} + ban {NOCOPY} on 600 training drafts x 4")
        box_job(
            f"ov_pool_r{r}",
            f"NOCOPY={NOCOPY} MODEL={W}/models/Qwen3-4B N=4 ../venv2/bin/python writer_gen.py ../data/rft_drafts.json "
            f"../data/ov_pool_r{r}.json OVP{r} {cands[best][1]}",
        )
        scp(f"paratera:{W}/data/ov_pool_r{r}.json", str(OV / f"pool_r{r}.json"))
        # prefilter on the cheap conditions (copy <= 0.3, habits, guards) before paying for fact checks
        src = open("scripts/filter_sft.py", encoding="utf-8").read().split("cands = []")[0]
        ns = {"__file__": str(ROOT / "scripts/filter_sft.py")}
        argv, sys.argv = sys.argv, ["filter_sft.py"]
        exec(src, ns)
        sys.argv = argv
        g = json.load(open(OV / f"pool_r{r}.json", encoding="utf-8"))
        D = ns["drafts"]
        pre = [
            x
            for x in g
            if ns["copy_share"](x["text"], D[x["source_id"]]["text"]) <= 0.3
            and ns["habits"](x["text"]) <= ns["HMAX"][x["register"]]
            and 0.75 <= len(x["text"]) / len(D[x["source_id"]]["text"]) <= 1.25
            and x.get("finish") == "stop"
        ]
        pre_f = f"data/facts/gen/ovpre_r{r}.json"
        json.dump(pre, open(pre_f, "w", encoding="utf-8"), ensure_ascii=False)
        log(f"round {r}: pool {len(g)} -> prefilter {len(pre)} on {len({x['source_id'] for x in pre})} drafts")
        fact_check("data/sft/rft_drafts.json", [pre_f], cap_min=CHECK_MAX_MIN)
        F = run_filter(pre_f, str(OV / f"filter_pool_r{r}.json"), 0.3)
        ok = {(x["source_id"], x["sample"]) for x in F if x["pass"]}
        new = [
            {
                "source_id": x["source_id"],
                "register": x["register"],
                "input": D[x["source_id"]]["text"],
                "target": x["text"],
            }
            for x in pre
            if (x["source_id"], x["sample"]) in ok
        ]
        pairs += new
        tf = f"data/sft/train_ov_r{r}.jsonl"
        with open(tf, "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        log(
            f"round {r}: +{len(new)} pairs (checked {len(F)}), total {len(pairs)} on {len({p['source_id'] for p in pairs})} drafts"
        )
        scp(tf, f"paratera:{W}/data/train_ov_r{r}.jsonl")
        ev = [e for e in sorted({max(1, epochs - 1), epochs})]
        gen_lines = "\n".join(
            f"MODEL={W}/models/Qwen3-4B N=4 ../venv2/bin/python writer_gen.py ../data/drafts40.json ../data/ov_r{r}_OV{r}E{e}.json "
            f"OV{r}E{e} {W}/ov{r}/adapter_ep{e}"
            for e in ev
        )
        box_job(
            f"ov_train_r{r}",
            f"MODEL={W}/models/Qwen3-4B INIT_ADAPTER={W}/sft1/adapter_ep2 EPOCHS={epochs} EVAL_EVERY=100000 "
            f"../venv2/bin/python sft_train.py ../data/train_ov_r{r}.jsonl ../data/val.jsonl {W}/ov{r}\n{gen_lines}",
        )
        files = {}
        for e in ev:
            a = f"OV{r}E{e}"
            scp(f"paratera:{W}/data/ov_r{r}_{a}.json", f"data/facts/gen/ov_r{r}_{a}.json")
            files[a] = f"data/facts/gen/ov_r{r}_{a}.json"
        res = evaluate(f"r{r}", files)
        for e in ev:
            a = f"OV{r}E{e}"
            if a in res:
                cands[a] = (res[a], f"{W}/ov{r}/adapter_ep{e}", epochs)
        best = pick(cands)
        log(
            f"round {r}: best so far {best} (content {cands[best][0]['content']:.0%}, pass@0.6 {cands[best][0]['pass06']:.0%})"
        )
    m = cands[best][0]
    log(
        f"END best {best} at {cands[best][1]}: content {m['content']:.0%} pass@0.6 {m['pass06']:.0%}"
        + (f" pass@0.3 {m['pass03']:.0%}" if "pass03" in m else "")
    )


if __name__ == "__main__":
    main()
