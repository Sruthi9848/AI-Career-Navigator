"""Thin Groq wrapper. Every model call in the app goes through chat(), so it is easy to test."""
from __future__ import annotations

import json
import os
import time

from dotenv import load_dotenv

from pathlib import Path

load_dotenv(Path(__file__).resolve().parent.parent / '.env', override=True)

BIG_MODEL = os.getenv("RF_BIG_MODEL", "openai/gpt-oss-120b")    # generator, optimizer, interviewer
SMALL_MODEL = os.getenv("RF_SMALL_MODEL", "openai/gpt-oss-20b")  # evaluator, extraction


class LLMError(RuntimeError):
    pass


def get_key() -> str:
    """The key from .env, cleaned of spaces, quotes and invisible characters."""
    k = os.getenv("GROQ_API_KEY", "")
    return k.strip().strip("\"'").replace("\ufeff", "").replace("\u200b", "").strip()


def has_key() -> bool:
    return bool(get_key())


def key_hint() -> str:
    """Safe description of the key for the sidebar (never the full key)."""
    k = get_key()
    if not k:
        return "no key"
    ok = k.startswith("gsk_") and 50 <= len(k) <= 60
    return f"{k[:4]}...{k[-4:]}, {len(k)} characters" + ("" if ok else " (does not look like a Groq key: it should start with gsk_ and be about 56 characters)")


def test_key() -> str:
    """Return '' if Groq accepts the key, otherwise the error text."""
    try:
        _get_client().models.list()
        return ""
    except Exception as e:  # noqa: BLE001
        return str(e)[:300]


_client = None
_client_key = None


def _get_client():
    global _client, _client_key
    key = get_key()
    if not key:
        raise LLMError("GROQ_API_KEY is not set. Add it to the .env file and restart the app.")
    if _client is None or key != _client_key:
        from groq import Groq

        _client = Groq(api_key=key)
        _client_key = key
    return _client


def chat(messages: list[dict], model: str | None = None, temperature: float = 0.4,
         max_tokens: int = 3000) -> str:
    """One chat completion. Retries on rate limits and empty replies."""
    model = model or BIG_MODEL
    client = _get_client()
    kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
    if "gpt-oss" in model:
        kwargs["reasoning_effort"] = "low"
    last: Exception | None = None
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(**kwargs)
            text = (resp.choices[0].message.content or "").strip()
            if text:
                return text
            last = LLMError("empty response")
        except Exception as e:  # noqa: BLE001 - SDK raises several error types
            last = e
            msg = str(e).lower()
            if "reasoning_effort" in msg and "reasoning_effort" in kwargs:
                kwargs.pop("reasoning_effort")
                continue
            if any(w in msg for w in ("rate", "429", "timeout", "overloaded", "503")):
                time.sleep(2 * (attempt + 1))
                continue
            raise LLMError(str(e)) from e
    raise LLMError(f"Groq call failed: {last}")


def extract_json(text: str):
    """Pull the first JSON object or array out of a model reply."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found in model reply")


def chat_json(messages: list[dict], model: str | None = None, **kw):
    text = chat(messages, model, **kw)
    try:
        return extract_json(text)
    except ValueError:
        retry = messages + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": "Return ONLY valid JSON. No prose, no code fences."},
        ]
        return extract_json(chat(retry, model, **kw))
