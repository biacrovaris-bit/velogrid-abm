"""Diagnose function calling with the LLM in .env (one tool round trip, ~3 API calls).

    uv run python scripts/check_tools.py
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from openai import OpenAI  # noqa: E402

from mobility_sim import MobilityModel, SimConfig  # noqa: E402
from mobility_sim.llm_backend import llm_settings  # noqa: E402
from mobility_sim.tools import TOOL_SPEC, evaluate_plan_tool, to_tool_message  # noqa: E402

s = llm_settings()
client = OpenAI(base_url=s["base_url"], api_key=s["api_key"], max_retries=0, timeout=90)
model_id = s["model"].removeprefix("openai/")
sim = MobilityModel(SimConfig())
sim.step()
hubs = ", ".join(sim.hubs)
messages = [{"role": "user", "content": f"Call evaluate_plan once with 40 vehicles and price 60 at every hub "
                                         f"({hubs}). After seeing the result, reply with one sentence."}]

print(f"Model: {model_id}\n\n[1] Request WITH tools ...")
try:
    r = client.chat.completions.create(model=model_id, messages=messages, tools=[TOOL_SPEC])
except Exception as e:
    print("FAILED at step 1:", type(e).__name__, str(e)[:1500])
    sys.exit(1)
msg = r.choices[0].message
print("tool_calls:", len(msg.tool_calls or []), "| content:", (msg.content or "")[:200])
raw = msg.model_dump(exclude_none=True)
print("raw assistant message keys:", list(raw), "| tool_call keys:",
      list(raw.get("tool_calls", [{}])[0]) if raw.get("tool_calls") else "-")
if not msg.tool_calls:
    print("The model did not call the tool.")
    sys.exit(1)

c = msg.tool_calls[0]
result = evaluate_plan_tool(sim, "VeloGrid", c.function.arguments)
print("tool ok:", result["ok"], "| error:", result.get("error", "-"))
tool_msg = {"role": "tool", "tool_call_id": c.id, "content": to_tool_message(result)}

variants = {
    "A (our current format)": {"role": "assistant", "content": msg.content, "tool_calls": [
        {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}]},
    "B (raw message from the API)": raw,
}
for name, assistant in variants.items():
    print(f"\n[2] Send tool result back, format {name} ...")
    try:
        r2 = client.chat.completions.create(model=model_id, messages=messages + [assistant, tool_msg],
                                            tools=[TOOL_SPEC])
        print("OK ->", (r2.choices[0].message.content or "")[:200])
    except Exception as e:
        print("FAILED:", type(e).__name__, str(e)[:1500])
