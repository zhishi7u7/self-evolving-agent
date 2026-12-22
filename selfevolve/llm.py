from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .config import Settings


class LLMError(RuntimeError):
    """Raised when a chat call fails after all retries."""


@dataclass
class Usage:
    calls: int = 0
    cached_calls: int = 0
    failed_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "cached_calls": self.cached_calls,
            "failed_calls": self.failed_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }


class UsageTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.usage = Usage()

    def record_call(self, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        with self._lock:
            self.usage.calls += 1
            self.usage.prompt_tokens += prompt_tokens or 0
            self.usage.completion_tokens += completion_tokens or 0

    def record_cached(self) -> None:
        with self._lock:
            self.usage.cached_calls += 1

    def record_failed(self) -> None:
        with self._lock:
            self.usage.failed_calls += 1

    def snapshot(self) -> dict:
        with self._lock:
            return self.usage.as_dict()


class Cache:
    """Persistent response cache keyed by (model, messages, params)."""

    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, key: str) -> str | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data.get("text")
        except Exception:  # noqa: BLE001
            return None

    def set(self, key: str, text: str) -> None:
        path = self._path(key)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"text": text}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)


def cache_key(model: str, messages: list[dict], temperature: float, max_tokens: int,
              reasoning_effort: str | None) -> str:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Backend(Protocol):
    def chat(self, messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 800,
             reasoning_effort: str = "none") -> str: ...


class OpenAIBackend:
    def __init__(self, settings: Settings, cache: Cache | None = None, usage: UsageTracker | None = None) -> None:
        from openai import OpenAI

        self.settings = settings
        self.client = OpenAI(
            api_key=settings.require_api_key(),
            base_url=settings.base_url,
            timeout=settings.request_timeout,
            max_retries=0,
        )
        self.cache = cache
        self.usage = usage or UsageTracker()

    def chat(self, messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 800,
             reasoning_effort: str = "none") -> str:
        key = cache_key(self.settings.model, messages, temperature, max_tokens, reasoning_effort)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                self.usage.record_cached()
                return hit

        extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
        last_err: Exception | None = None
        for attempt in range(self.settings.max_retries):
            try:
                r = self.client.chat.completions.create(
                    model=self.settings.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **extra,
                )
                text = (r.choices[0].message.content or "").strip()
                u = getattr(r, "usage", None)
                self.usage.record_call(
                    getattr(u, "prompt_tokens", 0) or 0,
                    getattr(u, "completion_tokens", 0) or 0,
                )
                if not text:
                    # transient empty content: never cache it, retry instead
                    last_err = LLMError("empty response content")
                    time.sleep(1.0 * (attempt + 1))
                    continue
                if self.cache is not None:
                    self.cache.set(key, text)
                return text
            except Exception as e:  # noqa: BLE001
                last_err = e
                is_rate = "429" in str(e) or "rate_limit" in str(e).lower() or "Concurrent" in str(e)
                wait = (
                    self.settings.rate_limit_sleep * (attempt + 1) + random.uniform(0, 1.5)
                    if is_rate
                    else 1.5 * (attempt + 1)
                )
                time.sleep(wait)
        self.usage.record_failed()
        raise LLMError(f"LLM call failed after {self.settings.max_retries} retries: {last_err}")


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> dict | None:
    """Robustly extract a JSON object from model output."""
    if not text:
        return None
    candidates = [text.strip()]
    m = _FENCE.search(text)
    if m:
        candidates.insert(0, m.group(1).strip())
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for c in candidates:
        try:
            v = json.loads(c)
            if isinstance(v, dict):
                return v
        except Exception:  # noqa: BLE001
            continue
    return None
