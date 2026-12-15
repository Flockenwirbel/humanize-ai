"""OpenAI-compatible chat calls, configured from .env."""

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

ENV_PATH = Path(".env")


def load_env():
    """Read .env into os.environ; values in .env win so edits apply on reload."""
    if not ENV_PATH.exists():
        return
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip().strip('"').strip("'")


def setting(name, default=""):
    return os.environ.get(name, default)


def provider(role):
    """role: CONSTRUCTION, GENERATOR, FEEDBACK, REVISER, CHECKER_A, JUDGE, CHECKER_B (the last five fall back to the generator's provider)."""
    name = setting(f"{role}_PROVIDER") or (
        setting("GENERATOR_PROVIDER", "GLM") if role not in ("CONSTRUCTION", "GENERATOR") else "GLM"
    )
    return {
        "name": name,
        "base_url": setting(f"{name}_BASE_URL").rstrip("/"),
        "api_key": setting(f"{name}_API_KEY"),
        "model": setting(f"{name}_MODEL"),
    }


def masked(key):
    if not key:
        return "未设置"
    return "****" + key[-4:] if len(key) > 8 else "****"


def status():
    out = []
    for role, label in (
        ("CONSTRUCTION", "任务构造"),
        ("GENERATOR", "初稿"),
        ("FEEDBACK", "建议（模拟小模型）"),
        ("REVISER", "改写"),
        ("CHECKER_A", "检查员 A"),
        ("JUDGE", "评判"),
        ("CHECKER_B", "检查员 B"),
    ):
        p = provider(role)
        out.append(
            {
                "role": label,
                "provider": p["name"],
                "base_url": p["base_url"] or "未设置",
                "model": p["model"] or "未设置",
                "api_key": masked(p["api_key"]),
                "ready": bool(p["base_url"] and p["api_key"] and p["model"]),
            }
        )
    return out


class LLMError(Exception):
    pass


def chat(role, messages, temperature=None):
    """Return (content, record) where record holds everything to log except the key."""
    p = provider(role)
    if not (p["base_url"] and p["api_key"] and p["model"]):
        raise LLMError(f"{p['name']} 未配置完整：请在 .env 中填写 {p['name']}_BASE_URL / _API_KEY / _MODEL")
    params = {
        "model": p["model"],
        "temperature": float(temperature if temperature is not None else setting("TEMPERATURE", "0.7")),
    }
    if (
        setting(f"{role}_TEMPERATURE", "") == "default"
    ):  # models that reject a non-default temperature (e.g. claude-sonnet-5-5)
        del params["temperature"]
    if setting(f"{role}_MAX_TOKENS", ""):  # optional output cap per role, e.g. FEEDBACK_MAX_TOKENS for runaway samples
        params["max_tokens"] = int(setting(f"{role}_MAX_TOKENS", ""))
    body = json.dumps({**params, "messages": messages}).encode()
    req = urllib.request.Request(
        p["base_url"] + "/chat/completions",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {p['api_key']}"},
    )
    record = {"provider": p["name"], "model": p["model"], "params": params, "messages": messages}
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=float(setting("REQUEST_TIMEOUT", "300"))) as resp:
            raw = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        record.update(
            latency_ms=int((time.monotonic() - start) * 1000),
            error=f"HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}",
        )
        return None, record
    except Exception as e:  # network errors, timeouts, bad JSON
        record.update(latency_ms=int((time.monotonic() - start) * 1000), error=repr(e))
        return None, record
    usage = raw.get("usage") or {}
    content = (raw.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    record.update(
        raw=raw,
        response=content,
        latency_ms=int((time.monotonic() - start) * 1000),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
    )
    if not content.strip():
        record["error"] = "空回复"
        return None, record
    return content, record


def chat_search(role, messages, temperature=None):
    """Like chat, but through the provider's Anthropic-compatible endpoint with server-side web search.

    The record also holds `search`: the queries run and the results (title, url) returned.
    """
    p = provider(role)
    base = setting(f"{p['name']}_ANTHROPIC_BASE_URL").rstrip("/")
    if not (base and p["api_key"] and p["model"]):
        raise LLMError(
            f"{p['name']} 未配置联网搜索：请在 .env 中填写 {p['name']}_ANTHROPIC_BASE_URL / _API_KEY / _MODEL"
        )
    params = {
        "model": p["model"],
        "temperature": float(temperature if temperature is not None else setting("TEMPERATURE", "0.7")),
        "max_tokens": int(setting("SEARCH_MAX_TOKENS", "8000")),
        "tools": [
            {"type": "web_search_20250305", "name": "web_search", "max_uses": int(setting("SEARCH_MAX_USES", "5"))}
        ],
    }
    body = json.dumps({**params, "messages": messages}).encode()
    req = urllib.request.Request(
        base + "/v1/messages",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "x-api-key": p["api_key"], "anthropic-version": "2023-06-01"},
    )
    record = {"provider": p["name"], "model": p["model"], "params": params, "messages": messages}
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=float(setting("REQUEST_TIMEOUT", "300"))) as resp:
            raw = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        record.update(
            latency_ms=int((time.monotonic() - start) * 1000),
            error=f"HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}",
        )
        return None, record
    except Exception as e:  # network errors, timeouts, bad JSON
        record.update(latency_ms=int((time.monotonic() - start) * 1000), error=repr(e))
        return None, record
    blocks = raw.get("content") or []
    results = []
    for b in blocks:
        if b.get("type") == "web_search_tool_result" and isinstance(b.get("content"), list):
            for r in b["content"]:
                r.pop("encrypted_content", None)  # opaque to us; only title and url are readable
                if r.get("url"):
                    results.append({"title": r.get("title"), "url": r["url"]})
    # The answer is the text after the last search; earlier text blocks are the model narrating its searches.
    last = max((i for i, b in enumerate(blocks) if b.get("type") == "web_search_tool_result"), default=-1)
    content = "".join(b.get("text", "") for b in blocks[last + 1 :] if b.get("type") == "text")
    usage = raw.get("usage") or {}
    record.update(
        raw=raw,
        response=content,
        latency_ms=int((time.monotonic() - start) * 1000),
        prompt_tokens=(usage.get("input_tokens") or 0) + (usage.get("cache_read_input_tokens") or 0),
        completion_tokens=usage.get("output_tokens"),
        search={
            "queries": [b.get("input", {}).get("query") for b in blocks if b.get("type") == "server_tool_use"],
            "results": results,
        },
    )
    if not content.strip():
        record["error"] = "空回复"
        return None, record
    return content, record
