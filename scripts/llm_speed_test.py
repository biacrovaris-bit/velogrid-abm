"""Find out WHY the LLM calls are slow.

    uv run python scripts/llm_speed_test.py

Times the same tiny prompt in 3 ways:
  A) direct API call, no retries      -> real speed of the model / your network
  B) direct API call, low reasoning   -> is the model "thinking" for too long?
  C) through CrewAI (what we use now) -> is CrewAI/LiteLLM adding the delay?
Rate-limit errors (HTTP 429, free tier) are shown instead of being retried silently.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mobility_sim.llm_backend import llm_settings, make_llm_callable  # noqa: E402
from openai import OpenAI  # noqa: E402

PROMPT = [{"role": "user", "content": "Reply with exactly: OK"}]


def timed(label, fn):
    t0 = time.time()
    try:
        out = fn()
        print(f"  {label}: {time.time() - t0:6.1f}s  -> {out}")
    except Exception as e:
        print(f"  {label}: {time.time() - t0:6.1f}s  ERROR {type(e).__name__}: {str(e)[:200]}")


def main():
    s = llm_settings()
    model = s["model"].removeprefix("openai/")
    print(f"Model: {model} | endpoint: {s['base_url']}\n")
    client = OpenAI(base_url=s["base_url"], api_key=s["api_key"], max_retries=0, timeout=120)

    def direct(**extra):
        r = client.chat.completions.create(model=model, messages=PROMPT, **extra)
        u = r.usage
        det = getattr(u, "completion_tokens_details", None) if u else None
        think = getattr(det, "reasoning_tokens", None) if det else None
        return f"{r.choices[0].message.content!r} (tokens out={u.completion_tokens if u else '?'}, thinking={think})"

    print("A) Direct call, default settings")
    for i in range(3):
        timed(f"call {i + 1}", direct)

    print("\nB) Direct call, reasoning_effort='low'")
    for i in range(2):
        timed(f"call {i + 1}", lambda: direct(reasoning_effort="low"))

    print("\nC) Through CrewAI (current setup)")
    llm = make_llm_callable(json_only=False)
    for i in range(2):
        timed(f"call {i + 1}", lambda: repr(llm(PROMPT[0]["content"])))


if __name__ == "__main__":
    main()
