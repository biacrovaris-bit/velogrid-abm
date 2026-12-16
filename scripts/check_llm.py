"""Step 2 smoke test: is the LLM in .env reachable, and can it drive VeloGrid?

    uv run python scripts/check_llm.py            # test 1 + test 2 (2 ticks)
    uv run python scripts/check_llm.py --ticks 3  # more ticks

Test 1 sends a one-line prompt. Test 2 plugs the real LLM into the template agent
(examples/llm_policy_template.py) and checks whether its decisions are valid JSON
matching the OperatorDecision schema (invalid ones fall back to the rule policy).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from mobility_sim import MobilityModel, SimConfig  # noqa: E402
from mobility_sim.llm_backend import llm_settings, make_llm_callable  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=2)
    args = ap.parse_args()

    s = llm_settings()
    if not (ROOT / ".env").exists():
        print("ERROR: no .env file. Copy .env.example to .env and fill in your key.")
        return 1
    print(f"Model: {s['model']}  |  endpoint: {s['base_url']}")

    # ---- Test 1: plain connection ----
    print("\n[Test 1] Connection ...")
    try:
        llm = make_llm_callable(json_only=False)
        t0 = time.time()
        reply = llm("Reply with exactly: OK, connected.")
    except Exception as e:  # show the real reason (wrong key, model name, Ollama not running...)
        print(f"FAILED: {type(e).__name__}: {e}")
        return 1
    print(f"Reply ({time.time() - t0:.1f}s): {reply.strip()[:200]}")

    # ---- Test 2: the LLM decides for VeloGrid inside the simulation ----
    from llm_policy_template import LLMOperatorPolicy

    print(f"\n[Test 2] VeloGrid run by the LLM for {args.ticks} tick(s) ...")
    t0 = time.time()
    policy = LLMOperatorPolicy(make_llm_callable(json_only=True))
    model = MobilityModel(SimConfig(n_ticks=args.ticks), policies={"VeloGrid": policy}).run()
    dec = model.decisions_df().query("operator == 'VeloGrid'")
    print(dec[["tick", "valid", "rationale"]].to_string(index=False, max_colwidth=90))
    llm_ok = ~dec["rationale"].fillna("").str.startswith("FALLBACK")
    n_ok = int((dec["valid"] & llm_ok).sum())
    print(f"\nDecisions taken by the LLM (valid JSON + schema): {n_ok}/{len(dec)}  ({time.time() - t0:.1f}s)")
    if n_ok < len(dec):
        print("The others were invalid LLM output -> the rule policy decided instead (rationale 'FALLBACK').")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
