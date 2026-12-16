"""LLM backend for the agentic layer (teammate B).

Reads the model settings from a ``.env`` file in the project root (same convention
as the class ``llm_config.get_crew_llm()``) and exposes:

* ``get_crew_llm(temperature)`` -> a CrewAI ``LLM`` object, for CrewAI Agents/Crews;
* ``make_llm_callable(temperature)`` -> a plain ``llm(prompt: str) -> str`` function,
  which is what ``examples/llm_policy_template.LLMOperatorPolicy`` expects;
* ``extract_json(text)`` -> strips Markdown fences / chatter around a JSON object.

The ``openai/`` prefix routes every backend (OpenAI, Gemini, Groq, local Ollama)
through the OpenAI-compatible Chat Completions API, as explained in the class slides.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_ROOT / ".env")

# Speed: stop CrewAI/LiteLLM from phoning home (telemetry, remote price table) on
# every start. On some networks those calls hang for minutes before timing out.
for _k, _v in {
    "CREWAI_DISABLE_TELEMETRY": "true",
    "OTEL_SDK_DISABLED": "true",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
}.items():
    os.environ.setdefault(_k, _v)


def llm_settings() -> dict[str, str]:
    """Current backend settings (the API key is never returned in full)."""
    raw_model = os.getenv("LLM_MODEL", "gemma4:e4b")
    return {
        "model": raw_model if raw_model.startswith("openai/") else f"openai/{raw_model}",
        "base_url": os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        "api_key": os.getenv("LLM_API_KEY", "ollama"),
    }


def get_crew_llm(temperature: float = 0.2):
    """CrewAI LLM client configured from .env (Cloud API or local Ollama)."""
    from crewai import LLM  # imported lazily so the simulation does not need CrewAI

    s = llm_settings()
    return LLM(model=s["model"], base_url=s["base_url"], api_key=s["api_key"], temperature=temperature)


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> str:
    """Return the JSON object inside an LLM reply.

    Small models often wrap JSON in ```json fences or add a sentence before/after it.
    We take the fenced block if there is one, otherwise the text between the first
    '{' and the last '}'. If nothing looks like JSON, the text is returned unchanged
    (Pydantic validation will then fail and the policy falls back to the rules).
    """
    text = (text or "").strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


class RateLimiter:
    """Sliding-window limiter: at most ``rpm`` calls in any 60-second window.

    The Gemini free tier allows ~15 requests/minute per model; going over returns
    HTTP 429. Waiting on our side is faster and cleaner than being rejected.
    """

    def __init__(self, rpm: int, window_s: float = 60.0):
        self.rpm, self.window_s = rpm, window_s
        self._calls: list[float] = []

    def wait(self) -> float:
        if self.rpm <= 0:
            return 0.0
        now = time.monotonic()
        self._calls = [t for t in self._calls if now - t < self.window_s]
        waited = 0.0
        if len(self._calls) >= self.rpm:
            waited = self.window_s - (now - self._calls[0]) + 0.5
            if waited > 1:
                print(f"   [pacing: {self.rpm} requests/min reached, waiting {waited:.0f}s]", flush=True)
            time.sleep(max(0.0, waited))
        self._calls.append(time.monotonic())
        return waited


_SHARED_LIMITER: RateLimiter | None = None


def shared_limiter() -> RateLimiter:
    """One limiter for ALL LLM clients of this process (strategist, critic, managing
    partner share the same per-minute quota of the API key)."""
    global _SHARED_LIMITER
    if _SHARED_LIMITER is None:
        _SHARED_LIMITER = RateLimiter(int(os.getenv("LLM_RPM", "14")))
    return _SHARED_LIMITER


_RETRY_IN = re.compile(r"retry in ([0-9.]+)s", re.IGNORECASE)


def suggested_wait_s(error: Exception) -> float | None:
    """Seconds the API asks us to wait (Gemini 429 says 'Please retry in 30.7s')."""
    m = _RETRY_IN.search(str(error))
    return float(m.group(1)) if m else None


def make_llm_callable(temperature: float = 0.2, json_only: bool = True) -> Callable[[str], str]:
    """Build ``llm(prompt) -> str`` backed by the model in .env.

    Uses the official OpenAI-compatible client directly (lighter and quieter than
    going through CrewAI). The experiments do not use CrewAI: the agent loop in
    llm_agent.py calls this client so that retries, the free-tier rate limit and
    Gemini's function calling stay under our control. ``get_crew_llm`` is kept only
    for compatibility with the class CrewAI examples.
    Calls are paced to ``LLM_RPM`` requests/minute (default 14, under the free-tier
    15). Errors are raised to the caller, whose retry logic decides what to do.
    With ``json_only=True`` the reply goes through ``extract_json``.
    """
    from openai import OpenAI

    s = llm_settings()
    client = OpenAI(base_url=s["base_url"], api_key=s["api_key"], max_retries=0, timeout=90)
    model = s["model"].removeprefix("openai/")
    limiter = shared_limiter()

    def llm(prompt: str) -> str:
        limiter.wait()
        r = client.chat.completions.create(model=model, temperature=temperature,
                                           messages=[{"role": "user", "content": prompt}])
        reply = r.choices[0].message.content or ""
        return extract_json(reply) if json_only else reply

    return llm


def make_tool_chat(temperature: float = 0.2) -> Callable[..., dict]:
    """Build ``chat(messages, tools=None) -> {"content": str, "tool_calls": [...]}``.

    Native function calling (OpenAI-compatible; works with Gemini and Ollama models that
    support tools). Each tool call is returned as ``{"id", "name", "arguments"}`` with
    ``arguments`` as a JSON string. Same pacing (``LLM_RPM``) as ``make_llm_callable``.
    """
    from openai import OpenAI

    s = llm_settings()
    client = OpenAI(base_url=s["base_url"], api_key=s["api_key"], max_retries=0, timeout=90)
    model = s["model"].removeprefix("openai/")
    limiter = shared_limiter()

    def chat(messages: list[dict], tools: list[dict] | None = None) -> dict:
        limiter.wait()
        kwargs = {"tools": tools} if tools else {}
        r = client.chat.completions.create(model=model, temperature=temperature, messages=messages, **kwargs)
        msg = r.choices[0].message
        calls = [{"id": c.id or f"call_{i}", "name": c.function.name, "arguments": c.function.arguments or "{}"}
                 for i, c in enumerate(msg.tool_calls or [])]
        # "raw" keeps provider-specific fields that must be sent back unchanged in the
        # next request (Gemini 3: the hidden thought_signature inside extra_content).
        return {"content": msg.content or "", "tool_calls": calls, "raw": msg.model_dump(exclude_none=True)}

    return chat
