"""Tiny, dependency-free LLM client. Every failure returns None so the agent can fall back
to its deterministic behaviour (an LLM outage must never break interface compliance).

Environment variables:
  ANTHROPIC_API_KEY  -> uses the Anthropic Messages API (default provider if set)
  OPENAI_API_KEY     -> uses an OpenAI-compatible chat API (OPENAI_BASE_URL optional)
  LLM_PROVIDER       -> force "anthropic" or "openai"
  LLM_MODEL          -> override the default model
  LLM_DISABLED=1     -> never call an LLM (used by the offline test-suite)
"""
from __future__ import annotations

import json
import os
import urllib.request


def provider():
    if os.environ.get("LLM_DISABLED"):
        return None
    forced = os.environ.get("LLM_PROVIDER")
    if forced:
        return forced
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return None


def available() -> bool:
    return provider() is not None


def _post(url, headers, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def complete(system: str, user: str, timeout: int = 25, max_tokens: int = 1500):
    p = provider()
    try:
        if p == "anthropic":
            out = _post("https://api.anthropic.com/v1/messages",
                        {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                        {"model": os.environ.get("LLM_MODEL", "claude-sonnet-5-5"), "max_tokens": max_tokens,
                         "system": system, "messages": [{"role": "user", "content": user}]}, timeout)
            return "".join(b.get("text", "") for b in out.get("content", []))
        if p == "openai":
            base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            out = _post(f"{base}/chat/completions",
                        {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                        {"model": os.environ.get("LLM_MODEL", "gpt-4o-mini"), "max_tokens": max_tokens,
                         "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                        timeout)
            return out["choices"][0]["message"]["content"]
    except Exception:
        return None
    return None


def complete_json(system: str, user: str, timeout: int = 25, max_tokens: int = 1500):
    text = complete(system, user, timeout, max_tokens)
    if not text:
        return None
    try:
        return json.loads(text[text.index("{"): text.rindex("}") + 1])
    except Exception:
        return None
