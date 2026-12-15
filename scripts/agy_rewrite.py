"""Gemini (via the user's local Antigravity app, Google subscription) as teacher rewriter, same prompt as codex_rewrite.py (2026-12-11).
Needs Antigravity running. The CSRF token is read from the running language_server's environment at start-up (never written anywhere).
usage: uv run python scripts/agy_rewrite.py items.json out.jsonl   (items as codex_rewrite.py; env AGY_MODEL pro). Serial, resumable.
Output {id, rewrite, conversation_id}. Reply text is read from ~/.gemini/antigravity/conversations/<id>.db (longest UTF-8 run in
the planner-response steps).
"""

import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from codex_rewrite import PROMPT, REG  # noqa: E402
from codex_absolute import REFERENCE  # noqa: E402

AGENTAPI = str(Path.home() / ".gemini/antigravity/bin/agentapi")
CONV = Path.home() / ".gemini/antigravity/conversations"
TEXT = re.compile(
    rb"(?:[\x09\x0a\x0d\x20-\x7e]|[\xc2-\xdf][\x80-\xbf]|[\xe0-\xef][\x80-\xbf]{2}|[\xf0-\xf4][\x80-\xbf]{3})+"
)


def server_env():
    pid = subprocess.run(
        ["pgrep", "-f", "language_server --standalone"], capture_output=True, text=True
    ).stdout.split()[0]
    env = subprocess.run(["ps", "-E", "-o", "command=", "-p", pid], capture_output=True, text=True).stdout
    tok = re.search(r"ANTIGRAVITY_SERVER_CSRF_TOKEN=(\S+)", env).group(1)
    ports = re.findall(
        r":(\d+) \(LISTEN\)",
        subprocess.run(
            ["lsof", "-nP", "-a", "-p", pid, "-iTCP", "-sTCP:LISTEN"], capture_output=True, text=True
        ).stdout,
    )
    for port in ports:  # the gRPC-web port is the one that answers with JSON instead of a transport error
        e = {**os.environ, "ANTIGRAVITY_LS_ADDRESS": f"127.0.0.1:{port}", "ANTIGRAVITY_CSRF_TOKEN": tok}
        r = subprocess.run(
            [AGENTAPI, "get-conversation-metadata", "00000000-0000-0000-0000-000000000000"],
            env=e,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if "server preface" not in r.stdout + r.stderr:
            return e
    raise SystemExit("no usable Antigravity port")


def reply(cid, prompt, wait=900):
    db = CONV / f"{cid}.db"
    t0 = time.time()
    while time.time() - t0 < wait:
        time.sleep(10)
        if not db.exists():
            continue
        rows = (
            sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            .execute("select step_type, status, step_payload from steps order by idx")
            .fetchall()
        )
        done = [p for t, s, p in rows if t == 15 and s == 3 and p]
        if done and all(s == 3 for _, s, _ in rows):
            runs = [x.strip() for p in done for x in pb_strings(p) if x.strip() and x.strip() not in prompt]
            return (
                max(runs, key=lambda x: sum("一" <= c <= "鿿" for c in x)) if runs else ""
            )  # the reply, not the English thinking
    return ""


def pb_strings(b, depth=0):
    """All length-delimited protobuf fields that decode as UTF-8 text (recursing into nested messages)."""
    out, i = [], 0
    while i < len(b):
        key, i = varint(b, i)
        if key is None:
            return out
        wt = key & 7
        if wt == 0:
            _, i = varint(b, i)
        elif wt == 1:
            i += 8
        elif wt == 5:
            i += 4
        elif wt == 2:
            n, i = varint(b, i)
            if n is None or i + n > len(b):
                return out
            chunk = b[i : i + n]
            i += n
            try:
                s = chunk.decode("utf-8")
                if s.isprintable() or "\n" in s:
                    out.append(s)
                    continue
            except UnicodeDecodeError:
                pass
            if depth < 8:
                out += pb_strings(chunk, depth + 1)
        else:
            return out
    return out


def varint(b, i):
    v, s = 0, 0
    while i < len(b):
        c = b[i]
        i += 1
        v |= (c & 0x7F) << s
        if not c & 0x80:
            return v, i
        s += 7
    return None, i


PROXY_VARS = ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy")


def api_rewrite(prompt):
    """Gemini API (OpenAI-compatible endpoint, user's key in .env, 2026-12-12): returns (text, response id, usage) or
    (None, error, None). Model GEMINI_MODEL (gemini-4-hydrogen), reasoning effort GEMINI_EFFORT (medium = the CLI's
    gemini-4-hydrogen-medium). 429 / 5xx / network errors are retried; anything else (auth, quota, bad request) stops."""
    import urllib.error
    import urllib.request

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from workbench import llm

    llm.load_env()
    body = json.dumps(
        {
            "model": os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen"),
            "reasoning_effort": os.environ.get("GEMINI_EFFORT", "medium"),
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode()
    err = ""
    for k in range(6):
        req = urllib.request.Request(
            os.environ["GEMINI_BASE_URL"].rstrip("/") + "/chat/completions",
            data=body,
            method="POST",
            headers={"Authorization": "Bearer " + os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                d = json.loads(r.read())
            return d["choices"][0]["message"]["content"].strip(), d.get("id"), d.get("usage")
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code} {e.read()[:300]!r}"
            if e.code != 429 and e.code < 500:
                return None, err, None
        except Exception as e:  # noqa: BLE001  (network)
            err = repr(e)[:300]
        print("gemini api transient; waiting", err[:120], flush=True)
        time.sleep(30 * (k + 1))
    return None, err, None


def cli_rewrite(prompt, model=None):
    """Official agy CLI print mode (found 2026-12-11): returns (text, conversation_id, usage) or (None, error, None).
    GEMINI_BACKEND=api sends the call to the Gemini API instead (api_rewrite).
    AGY_DIRECT=1 (default): bypass the local proxy — the user is in Singapore, and the proxy's exit node sometimes lands in a
    region Gemini refuses ("User location is not supported"). That error is retried every LOC_WAIT s for up to LOC_TRIES times."""
    if os.environ.get("GEMINI_BACKEND") == "api":
        return api_rewrite(prompt)
    env = {k: v for k, v in os.environ.items() if not (os.environ.get("AGY_DIRECT", "1") == "1" and k in PROXY_VARS)}
    for _ in range(int(os.environ.get("LOC_TRIES", 15))):
        r = subprocess.run(
            [
                "agy",
                "-p",
                prompt,
                "--model",
                model or os.environ.get("AGY_MODEL", "gemini-4-hydrogen-medium"),
                "--output-format",
                "json",
            ],
            capture_output=True,
            text=True,
            timeout=1200,
            cwd="/tmp",
            env=env,
        )
        try:
            j = json.loads(r.stdout)
        except Exception:  # noqa: BLE001
            return None, (r.stdout + r.stderr)[-300:], None
        if j.get("status") == "SUCCESS":
            return j["response"].strip(), j["conversation_id"], j.get("usage")
        if not any(
            s in str(j.get("error"))
            for s in ("location is not supported", "network issue", "EOF", "not recognized as a known model")
        ):
            return None, str(j)[-300:], None  # quota and anything unknown: stop
        print("agy transient (location/network); waiting", str(j.get("error"))[:80], flush=True)
        time.sleep(int(os.environ.get("LOC_WAIT", 120)))
    return None, "location refused for LOC_TRIES tries", None


if __name__ == "__main__" and os.environ.get("AGY_LEGACY") != "1":  # default path: agy CLI, AGY_WORKERS in parallel
    from concurrent.futures import ThreadPoolExecutor

    items = json.load(open(sys.argv[1], encoding="utf-8"))
    out = sys.argv[2]
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()

    def one(p):
        prompt = PROMPT.format(
            reg=REG[p["register"]], ref=REFERENCE, **{k: p[k] for k in ("topic", "purpose", "points", "text")}
        )
        text, cid, usage = cli_rewrite(prompt)
        if text is None:
            print("STOP agy failed", p["id"], cid, flush=True)
            return
        with open(out, "a", encoding="utf-8") as f:
            f.write(
                json.dumps({"id": p["id"], "rewrite": text, "conversation_id": cid, "usage": usage}, ensure_ascii=False)
                + "\n"
            )
        print(p["id"], len(p["text"]), "->", len(text), flush=True)

    with ThreadPoolExecutor(int(os.environ.get("AGY_WORKERS", 3))) as ex:
        list(ex.map(one, [p for p in items if p["id"] not in done]))

elif __name__ == "__main__":  # legacy path: app's agentapi + reading the conversation store
    items = json.load(open(sys.argv[1], encoding="utf-8"))
    out = sys.argv[2]
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    env = server_env()
    for p in items:
        if p["id"] in done:
            continue
        prompt = PROMPT.format(
            reg=REG[p["register"]], ref=REFERENCE, **{k: p[k] for k in ("topic", "purpose", "points", "text")}
        )
        r = subprocess.run(
            [
                AGENTAPI,
                "new-conversation",
                f"--model={os.environ.get('AGY_MODEL', 'pro')}",
                "--title=humanize rewrite",
                prompt,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            cwd="/tmp",
        )
        try:
            cid = json.loads(r.stdout)["response"]["newConversation"]["conversationId"]
        except Exception:  # noqa: BLE001
            print("STOP start failed", p["id"], (r.stdout + r.stderr)[-300:], flush=True)
            break
        ans = reply(cid, prompt)
        if len(ans) < 200:
            print("noanswer", p["id"], cid, repr(ans[:200]), flush=True)
            continue
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": p["id"], "rewrite": ans, "conversation_id": cid}, ensure_ascii=False) + "\n")
        print(p["id"], len(p["text"]), "->", len(ans), flush=True)
