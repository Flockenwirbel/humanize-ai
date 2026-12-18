"""Project paths, the base model and the .env reader. Nothing here imports torch, so every module can use it.

ROOT is the repo root; the env var ROOT overrides it (the box loops export ROOT=/root/work/hz).
"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("ROOT") or Path(__file__).resolve().parents[1])
DATA = ROOT / "data"
MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")  # the box path; models never live on the Mac


def read_env(path=None):
    """KEY=value lines of .env (comments and trailing ' # ...' dropped). Read fresh on every call."""
    e = {}
    for l in open(path or ROOT / ".env", encoding="utf-8"):
        if "=" in l and not l.lstrip().startswith("#"):
            k, v = l.split("=", 1)
            e[k.strip()] = v.split(" #")[0].strip().strip('"')
    return e


def load_env_into_os(path=None):
    """Put .env values into os.environ without overriding what is already set."""
    for k, v in read_env(path).items():
        os.environ.setdefault(k, v)
