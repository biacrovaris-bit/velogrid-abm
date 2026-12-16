"""Find the fastest model available with your API key.

    uv run python scripts/find_fast_model.py

Lists the models your key can use (only the light "flash"/"lite"/"mini"/"gemma"
ones, to keep it short), sends each one the same tiny prompt twice and ranks them
by speed. Busy models (HTTP 503 / 429) show as errors instead of making you wait.
Then put the winner in .env:  LLM_MODEL=<name>
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mobility_sim.llm_backend import llm_settings  # noqa: E402
from openai import OpenAI  # noqa: E402

KEYWORDS = ("flash", "lite", "mini", "gemma", "instant", "8b")
SKIP = ("image", "tts", "audio", "embedding", "vision", "live", "veo", "imagen")


def main():
    s = llm_settings()
    client = OpenAI(base_url=s["base_url"], api_key=s["api_key"], max_retries=0, timeout=30)
    names = sorted({m.id.removeprefix("models/") for m in client.models.list()})
    cands = [n for n in names if any(k in n.lower() for k in KEYWORDS) and not any(k in n.lower() for k in SKIP)]
    print(f"{len(names)} models on your key; testing {len(cands)} light ones (max 30s each)...\n")
    results = []
    for name in cands:
        times, err = [], ""
        for _ in range(2):
            t0 = time.time()
            try:
                r = client.chat.completions.create(model=name, messages=[{"role": "user", "content": "Reply with exactly: OK"}])
                times.append(time.time() - t0)
                if not (r.choices[0].message.content or "").strip():
                    err = "empty reply"
            except Exception as e:
                err = f"{type(e).__name__} {getattr(e, 'status_code', '')}".strip()
                break
        best = min(times) if times else None
        results.append((best if best is not None and not err else 9e9, name, times, err))
        print(f"  {name:45s} " + (f"{', '.join(f'{t:.1f}s' for t in times)}" if times else "") + (f"  ERROR {err}" if err else ""))
    ok = sorted(r for r in results if r[0] < 9e9)
    print("\nRanking (fastest first):")
    for best, name, _, _ in ok[:5]:
        print(f"  {best:5.1f}s  {name}")
    if ok:
        print(f"\n-> Suggestion: in .env set  LLM_MODEL={ok[0][1]}")
    else:
        print("\nNo model answered in time. Try again later, or use another provider (e.g. Groq).")


if __name__ == "__main__":
    main()
