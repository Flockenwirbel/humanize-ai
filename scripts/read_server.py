"""Serve only the blind single-text reading page (/read) without the workbench database (2026-12-16: Fedor not mounted).
Reuses the route functions in workbench/app.py. usage: uv run python scripts/read_server.py  -> http://127.0.0.1:8766/read
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from workbench import app as wb  # noqa: E402

app = FastAPI()
app.get("/read")(wb.read_page)
app.get("/api/read/next")(wb.read_next)
app.post("/api/read/verdict")(wb.read_verdict)

if __name__ == "__main__":
    print("盲读：http://127.0.0.1:8766/read")
    uvicorn.run(app, host="127.0.0.1", port=8766, log_level="warning")
