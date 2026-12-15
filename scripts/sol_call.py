"""One Sol call -> (answer text, error tail). SOL_BACKEND=api: OpenAI-compatible relay (.env OPENAI_*), model CODEX_MODEL
(default gpt-6.2-sol); otherwise `codex exec` (the original path). Usage log: data/sol_api_usage.jsonl (tokens per call)."""

import json
import os
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = os.environ.get("CODEX_MODEL", "gpt-6.2-sol")


def _env():
    e = {}
    for l in open(ROOT / ".env", encoding="utf-8"):
        if "=" in l and not l.lstrip().startswith("#"):
            k, v = l.split("=", 1)
            e[k.strip()] = v.split(" #")[0].strip().strip('"')
    return e


FLAG = (
    ROOT / "data/sol_api_fallback.flag"
)  # SOL_BACKEND=auto: written when Codex hits its usage limit; from then on every auto call uses the API


def run(prompt):
    if os.environ.get("SOL_BACKEND") == "auto":
        if not FLAG.exists():
            for k in range(4):  # 429 / rate limit = burst throttling, not an exhausted subscription: back off and retry
                ans, err = _codex(prompt)
                if (
                    ans.strip()
                    or not any(w in err.lower() for w in ("rate limit", "429", "too many requests"))
                    or "usage limit" in err.lower()
                ):
                    break
                time.sleep(30 * (k + 1))
            if ans.strip() or not any(w in err.lower() for w in ("usage limit", "limit reached", "quota")):
                return ans, err
            FLAG.write_text(f"{int(time.time())} {err[-150:]}\n")
        return _api(prompt)
    if os.environ.get("SOL_BACKEND") == "api":
        return _api(prompt)
    return _codex(prompt)


def _api(prompt):
    if True:
        e = _env()
        body = json.dumps(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "reasoning_effort": os.environ.get("SOL_EFFORT", "medium"),
            }
        ).encode()  # codex config: model_reasoning_effort = medium
        err, fails, noreason = "", 0, 0
        # 2026-12-15 (findings §28): the relay intermittently answers without reasoning (0 reasoning tokens), and those answers score
        # higher -> such an answer is rejected and the call retried (up to MAX_NOREASON times; then the call fails)
        while fails < 4 and noreason < int(os.environ.get("MAX_NOREASON", 8)):
            try:
                req = urllib.request.Request(
                    e["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions",
                    data=body,
                    headers={"Authorization": "Bearer " + e["OPENAI_API_KEY"], "Content-Type": "application/json"},
                )
                d = json.load(urllib.request.urlopen(req, timeout=600))
                u = d.get("usage", {})
                rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                with open(ROOT / "data/sol_api_usage.jsonl", "a") as f:
                    f.write(json.dumps({"t": int(time.time()), **u, "rejected": rt == 0}) + "\n")
                if rt == 0:
                    noreason += 1
                    err = "no reasoning"
                    time.sleep(2)
                    continue
                return d["choices"][0]["message"]["content"] or "", ""
            except Exception as x:  # noqa: BLE001
                err = repr(x)[-200:]
                if "403" in err or "401" in err:
                    break
                fails += 1
                time.sleep(10 * fails)
        return "", "api " + err


def _codex(prompt):
    # 2026-12-15 (user: use the subscription; findings §28): --json gives the turn's usage; an answer with 0 reasoning tokens is
    # rejected and retried like the API path; usage logged to data/sol_codex_usage.jsonl
    for k in range(int(os.environ.get("MAX_NOREASON", 8))):
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            last = f.name
        r = subprocess.run(
            [
                "codex",
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "-s",
                "read-only",
                "-m",
                MODEL,
                "--json",
                "-o",
                last,
                "-",
            ],
            input=prompt,
            capture_output=True,
            text=True,
            timeout=900,
            cwd=tempfile.gettempdir(),
        )
        ans = open(last, encoding="utf-8").read() if os.path.exists(last) else ""
        if os.path.exists(last):
            os.unlink(last)
        u = {}
        for line in r.stdout.splitlines():
            if '"turn.completed"' in line:
                try:
                    u = json.loads(line).get("usage", {})
                except ValueError:
                    pass
        rt = u.get("reasoning_output_tokens")
        with open(ROOT / "data/sol_codex_usage.jsonl", "a") as f:
            f.write(json.dumps({"t": int(time.time()), **u, "rejected": bool(ans.strip()) and rt == 0}) + "\n")
        if ans.strip() and rt == 0:
            time.sleep(2)
            continue
        return ans, f"{r.returncode} {(r.stderr or ans)[-200:]}"
    return "", "codex no reasoning"
