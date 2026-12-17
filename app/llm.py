"""OpenAI-compatible chat-completions adapter (target: Gemini's OpenAI endpoint)."""
import hashlib
import json
import logging
import os
import time
from pathlib import Path

import httpx

log = logging.getLogger("anc.llm")
CACHE_PATH = Path(__file__).resolve().parent.parent / "outputs" / "llm_cache.json"
DEFAULT_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_RETRIES = 4
RETRYABLE = {429, 500, 502, 503, 504}


def llm_enabled() -> bool:
    return bool(os.getenv("LLM_API_KEY"))


def _load_cache() -> dict:
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")


def chat(messages: list[dict]) -> str | None:
    """Return the model's text, or None on any failure (caller falls back to offline)."""
    key = os.getenv("LLM_API_KEY")
    if not key:
        return None
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
    base = os.getenv("LLM_BASE_URL", DEFAULT_BASE)
    if not base.endswith("/"):
        base += "/"

    cache_key = hashlib.sha256(json.dumps([model, messages], sort_keys=True).encode()).hexdigest()
    cache = _load_cache()
    if cache_key in cache:
        return cache[cache_key]

    body = {"model": model, "messages": messages, "temperature": 0,
            "max_tokens": 2048, "reasoning_effort": "low"}
    headers = {"Authorization": f"Bearer {key}"}
    delay = 1.0
    for attempt in range(MAX_RETRIES):
        try:
            r = httpx.post(base + "chat/completions", json=body, headers=headers, timeout=60)
        except httpx.HTTPError as exc:
            log.warning("LLM request error: %s", type(exc).__name__)
            return None
        if r.status_code in RETRYABLE:  # rate limit or transient server trouble
            log.warning("LLM %d (attempt %d), backing off %.0fs", r.status_code, attempt + 1, delay)
            time.sleep(delay)
            delay *= 2
            continue
        if r.status_code == 400 and "reasoning_effort" in body:
            body.pop("reasoning_effort")  # provider doesn't support it; retry without
            continue
        if r.status_code != 200:
            log.warning("LLM HTTP %d", r.status_code)
            return None
        try:
            text = r.json()["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, ValueError, AttributeError):
            log.warning("LLM response malformed")
            return None
        if not text:
            return None
        cache[cache_key] = text
        _save_cache(cache)
        return text
    log.warning("LLM retries exhausted; falling back to offline")
    return None
