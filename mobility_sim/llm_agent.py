"""LLM-driven operator agent (teammate B) — production version of the template.

Agentic loop run once per tick (``decide``):

    OBSERVE  -> the MarketObservation table for every hub
    RECALL   -> last ``memory_size`` episodes: decision, outcome, lesson learned
    PLAN     -> the LLM writes a short plan before choosing numbers ("plan" field)
    ACT      -> fleet + price per hub, validated against the Pydantic contract
    REFLECT  -> next tick, a second LLM call (the "critic" role) compares the previous
                plan with what actually happened. It receives FACTS computed in Python
                (profit/share change, own vs rival prices, congested/idle hubs, hubs that
                gained/lost riders) so it reasons on exact numbers, never invented ones.
    UPDATE   -> the lesson goes into episodic memory and the critic rewrites up to 3
                "strategy notes" (long-term memory) shown in every following prompt.

Tools (step 5): when the agent is given a ``chat`` function (native function calling)
and bound to the model (``agent.bind(model)``), PLAN uses the ``evaluate_plan``
what-if simulator (mobility_sim/tools.py): the LLM proposes a plan, the tool returns
projected profit/share/equity, the LLM may revise, then answers. Tool-call metrics
(calls, invalid calls, bypass) are logged for the validation protocol.

Robustness (step 3), so a weak or busy model never breaks a run:
* JSON is extracted from fences/chatter (``llm_backend.extract_json``);
* hubs the LLM forgets keep their current fleet/price ("repaired");
* an invalid answer gets ONE retry with the validation error fed back to the LLM;
* if that also fails (or the API errors), the rule policy decides ("fallback").
Every tick is logged (status, attempts, latency, error, plan, rationale, raw reply)
so the multi-run validation can measure schema compliance and stability.
"""
from __future__ import annotations

import json
import time
from typing import Callable

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from .llm_backend import extract_json, suggested_wait_s
from .policies import HeuristicPolicy
from .schemas import MarketObservation, NodeAllocation, OperatorDecision
from .tools import COMPARE_SPEC, TOOL_SPEC, compare_options_tool, evaluate_plan_tool, to_tool_message

TOOL_INSTRUCTIONS = """

TOOLS (what-if simulators over the next {horizon} months; they assume the rival does not react):
1. Call compare_options FIRST to see how different fleet sizes and price levels would perform.
   You may call it again with other fleet_scales / price_changes to explore further.
2. Optionally call evaluate_plan to fine-tune a specific plan (e.g. move vehicles between hubs).
3. Give the final JSON answer (plan, allocations, rationale). You may copy the allocations of an option.
Judge options on AVERAGE profit over the horizon, not only the first month: winning riders takes time.
The rival may react, so prefer robust options over extreme ones. Never invent projections."""

SYSTEM = """You are the fleet & pricing strategist of {operator}, an e-scooter operator in Porto-North competing with {rival}.
Every month (tick) you choose, for EVERY hub, a fleet size (vehicles, integer) and a monthly pass price (EUR).
Economics: your marginal cost is {c} EUR per vehicle per month, whether the vehicle is used or not.
One vehicle serves about {rpv} subscribers before waits and surge pricing appear.
Rules: combined fleet of both operators is capped at {cap} (excess is cut proportionally).
If your total fleet exceeds {thr} vehicles you must give a {disc:.0%} discount at low-income hubs.
Goal: maximise profit over the whole simulation, not only this month. Learn from MEMORY.

Answer ONLY with one JSON object, no other text:
{{"plan": "<1-2 sentences: what you will change and why>",
  "allocations": [{{"hub": "<exact hub name>", "fleet": <int>, "price": <float>}}, ...one entry per hub...],
  "rationale": "<1-2 sentences justifying the numbers>"}}
Use exactly these hub names: {hubs}."""


class LLMResponse(BaseModel):
    """What the LLM must return (contract for the PLAN + ACT steps)."""

    plan: str = Field("", description="Short plan written before choosing the numbers")
    allocations: list[NodeAllocation]
    rationale: str = ""


class ReflectionResponse(BaseModel):
    """What the critic must return (contract for the REFLECT + UPDATE steps)."""

    assessment: str = Field(..., description="Did the plan work? Cite the facts.")
    lesson: str = Field(..., description="One concrete lesson for the next decisions")
    strategy_notes: list[str] = Field(default_factory=list, description="Up to 3 standing rules (long-term memory)")


REFLECT_PROMPT = """You are the strategy critic of {operator}. Judge last month's decision honestly.
Do not defend the plan: if profit or market share fell, say so and explain why using the FACTS.
Pay attention to: prices vs the rival's, hubs with congestion (lost riders, surge) or idle vehicles
(vehicles cost {c} EUR each even when unused), and hubs where riders were won or lost.

PLAN that was executed: {plan}

FACTS (computed exactly, trust these numbers):
{facts}

CURRENT STRATEGY NOTES: {notes}

Answer ONLY with one JSON object:
{{"assessment": "<2 sentences: did it work and why>",
  "lesson": "<1 concrete, actionable lesson, e.g. which hubs/prices to change>",
  "strategy_notes": ["<up to 3 short standing rules; keep good old ones, drop wrong ones>"]}}"""


class LLMOperatorAgent:
    def __init__(
        self,
        llm: Callable[[str], str],
        memory_size: int = 5,
        max_retries: int = 1,
        name: str = "llm",
        api_retries: int = 3,
        api_backoff_s: float = 5.0,
        reflect_with_llm: bool = True,
        chat: Callable[..., dict] | None = None,
        max_tool_rounds: int = 4,
        tool_horizon: int = 6,
    ):
        self.llm = llm
        self.memory_size = memory_size
        self.max_retries = max_retries
        self.api_retries = api_retries
        self.api_backoff_s = api_backoff_s
        self.name = name
        self.reflect_with_llm = reflect_with_llm
        self.api_errors = 0                   # busy/rate-limit errors absorbed by retries
        self.chat = chat                      # native function-calling client (step 5)
        self.max_tool_rounds = max_tool_rounds
        self.tool_horizon = tool_horizon
        self.model = None                     # set by bind(); needed by the what-if tool
        self.memory: list[dict] = []          # episodic memory (last memory_size ticks)
        self.strategy_notes: list[str] = []   # long-term memory, rewritten by the critic
        self.reflection_log: list[dict] = []
        self.log: list[dict] = []
        self.fallback = HeuristicPolicy()
        self._pending: dict | None = None

    def bind(self, model) -> "LLMOperatorAgent":
        """Give the agent access to the simulation for the what-if tool (never modified)."""
        self.model = model
        return self

    def note_override(self, note: str, approved: OperatorDecision) -> None:
        """Called by the Managing Partner when it changes this agent's plan (memory update)."""
        if self._pending is not None:
            self._pending["plan"] = (self._pending.get("plan") or "") + " || " + note
            self._pending["fleet"] = approved.total_fleet
        if self.log:
            self.log[-1]["override"] = note

    @property
    def uses_tools(self) -> bool:
        return self.chat is not None and self.model is not None

    # ------------------------------------------------------------------ loop
    def decide(self, obs: MarketObservation) -> OperatorDecision:
        self._reflect_and_update(obs)                       # REFLECT + UPDATE (previous move)
        prompt = self._build_prompt(obs)                    # OBSERVE + RECALL
        if self.uses_tools:                                 # PLAN (with tools) + ACT
            decision, entry = self._plan_and_act_tools(obs, prompt + TOOL_INSTRUCTIONS.format(horizon=self.tool_horizon))
        else:                                               # PLAN + ACT
            decision, entry = self._plan_and_act(obs, prompt)
        self._pending = {
            "tick": obs.tick,
            "fleet": decision.total_fleet,
            "avg_price": sum(a.price for a in decision.allocations) / max(1, len(decision.allocations)),
            "plan": entry["plan"],
            "profit_before": obs.my_profit_last_tick,
            "share_before": obs.my_market_share,
            "hubs_before": {n.hub: n.my_subscribers for n in obs.nodes},
            "decided": {a.hub: (a.fleet, a.price) for a in decision.allocations},
        }
        self.log.append(entry)
        return decision

    # ------------------------------------------------------------------ steps
    def _reflect_and_update(self, obs: MarketObservation) -> None:
        if self._pending is None:
            return
        m = self._pending
        m["profit_after"] = obs.my_profit_last_tick
        m["share_after"] = obs.my_market_share
        facts = self._facts(m, obs)
        rule_lesson = self._rule_reflection(m)
        entry = {"agent": self.name, "tick": obs.tick, "reviewed_tick": m["tick"], "mode": "rules",
                 "status": "ok", "latency_s": 0.0, "error": "", "assessment": "", "lesson": rule_lesson,
                 "strategy_notes": " | ".join(self.strategy_notes), "facts": facts}
        if self.reflect_with_llm:
            entry["mode"] = "llm"
            t0 = time.time()
            prompt = REFLECT_PROMPT.format(operator=obs.operator, c=obs.marginal_cost, plan=m["plan"] or "(none)",
                                           facts=facts, notes="; ".join(self.strategy_notes) or "(none yet)")
            try:
                r = ReflectionResponse.model_validate_json(extract_json(self._call(prompt)))
                self.strategy_notes = [n.strip() for n in r.strategy_notes if n.strip()][:3]   # UPDATE long-term
                entry.update(assessment=r.assessment, lesson=r.lesson,
                             strategy_notes=" | ".join(self.strategy_notes))
            except Exception as e:  # invalid / API error -> keep the deterministic lesson
                entry.update(status="fallback", error=f"{type(e).__name__}: {str(e)[:200]}")
            entry["latency_s"] = round(time.time() - t0, 2)
        m["lesson"] = entry["lesson"]
        m["assessment"] = entry["assessment"]
        for k in ("hubs_before", "decided"):  # keep memory small for the prompt
            m.pop(k, None)
        self.memory = (self.memory + [m])[-self.memory_size:]   # UPDATE episodic
        self.reflection_log.append(entry)
        self._pending = None

    @staticmethod
    def _rule_reflection(m: dict) -> str:
        dp = m["profit_after"] - m["profit_before"]
        ds = m["share_after"] - m["share_before"]
        verdict = "worked" if dp >= 0 and ds >= 0 else "did NOT fully work"
        return f"profit {dp:+.0f} EUR, share {ds:+.1%} -> the plan {verdict}"

    @staticmethod
    def _facts(m: dict, obs: MarketObservation) -> str:
        """Exact outcome numbers for the critic (deterministic 'tool' output)."""
        nodes = obs.nodes
        my_avg = sum(n.my_price for n in nodes) / len(nodes)
        rv_avg = sum(n.rival_price for n in nodes) / len(nodes)
        cong = [f"{n.hub} (load {n.my_load:.2f})" for n in nodes if n.my_load is not None and n.my_load > 1.2]
        idle = [f"{n.hub} ({n.my_fleet} veh, {n.my_subscribers:.0f} riders)" for n in nodes
                if n.my_fleet > 0 and (n.my_load or 0) < 0.5]
        delta = {n.hub: n.my_subscribers - m["hubs_before"].get(n.hub, 0.0) for n in nodes}
        won = sorted(((d, h) for h, d in delta.items() if d > 0), reverse=True)[:3]
        lost = sorted((d, h) for h, d in delta.items() if d < 0)[:3]
        cheaper = [n.hub for n in nodes if n.rival_price < n.my_price - 1]
        lines = [
            f"- profit: {m['profit_before']:.0f} -> {m['profit_after']:.0f} EUR ({m['profit_after'] - m['profit_before']:+.0f})",
            f"- market share: {m['share_before']:.1%} -> {m['share_after']:.1%}",
            f"- my total fleet {m['fleet']} (cost {m['fleet'] * obs.marginal_cost:.0f} EUR/month); rival fleet {obs.rival_total_fleet}",
            f"- my average price {my_avg:.1f} EUR vs rival {rv_avg:.1f} EUR; rival cheaper at {len(cheaper)}/{len(nodes)} hubs",
            f"- congested hubs (riders waiting, surge): {', '.join(cong) or 'none'}",
            f"- idle hubs (paying for unused vehicles): {', '.join(idle) or 'none'}",
            "- riders won: " + (", ".join(f"{h} {d:+.0f}" for d, h in won) or "none"),
            "- riders lost: " + (", ".join(f"{h} {d:+.0f}" for d, h in lost) or "none"),
        ]
        if obs.events:
            lines.append("- events: " + "; ".join(obs.events))
        return "\n".join(lines)

    def _build_prompt(self, obs: MarketObservation) -> str:
        hubs = ", ".join(n.hub for n in obs.nodes)
        recall = "\n".join(
            f"- tick {m['tick']}: plan '{m['plan'][:120]}' | fleet {m['fleet']}, avg price {m['avg_price']:.1f} "
            f"-> profit {m['profit_after']:.0f}, share {m['share_after']:.1%}. Lesson: {m['lesson']}"
            for m in self.memory
        ) or "(no memory yet - first decision)"
        notes = "\n".join(f"- {n}" for n in self.strategy_notes) or "(none yet)"
        return (
            SYSTEM.format(operator=obs.operator, rival=obs.rival, c=obs.marginal_cost, rpv=obs.riders_per_vehicle,
                          cap=obs.fleet_cap, thr=obs.discount_threshold, disc=obs.low_income_discount, hubs=hubs)
            + "\n\nMARKET (one row per hub; wait in minutes, '-' = no service):\n" + obs.to_prompt_table()
            + "\n\nSTRATEGY NOTES (lessons you decided to keep):\n" + notes
            + "\n\nMEMORY (your previous decisions and what happened):\n" + recall
        )

    def _plan_and_act(self, obs: MarketObservation, prompt: str) -> tuple[OperatorDecision, dict]:
        entry = {"agent": self.name, "tick": obs.tick, "status": "", "attempts": 0, "latency_s": 0.0,
                 "error": "", "repaired_hubs": "", "plan": "", "rationale": "", "raw_reply": ""}
        msg, t0 = prompt, time.time()
        for attempt in range(1 + self.max_retries):
            entry["attempts"] = attempt + 1
            try:
                raw = self._call(msg)
            except Exception as e:  # API still failing after the waits
                entry["error"] = f"API {type(e).__name__}: {str(e)[:200]}"
                continue
            entry["raw_reply"] = (raw or "")[:2000]
            try:
                resp, repaired = self._parse(raw, obs)
            except (ValidationError, ValueError) as e:
                entry["error"] = str(e).replace("\n", " ")[:300]
                msg = (prompt + "\n\nYOUR PREVIOUS ANSWER WAS INVALID:\n" + entry["error"]
                       + "\nReturn the corrected JSON object only.")
                continue
            entry.update(status="ok" if attempt == 0 else "ok_after_retry", plan=resp.plan,
                         rationale=resp.rationale, repaired_hubs=",".join(repaired), error="")
            if repaired:
                entry["status"] += "+repaired"
            entry["latency_s"] = round(time.time() - t0, 2)
            return OperatorDecision(allocations=resp.allocations, rationale=resp.rationale), entry

        decision = self.fallback.decide(obs)                # rules decide this tick
        decision.rationale = "FALLBACK (invalid LLM output): " + decision.rationale
        entry.update(status="fallback", rationale=decision.rationale, latency_s=round(time.time() - t0, 2))
        return decision, entry

    def _chat(self, messages: list[dict], tools: list[dict] | None) -> dict:
        """Same retry/wait policy as _call, for the function-calling client."""
        return self._call(lambda: self.chat(messages, tools))

    def _plan_and_act_tools(self, obs: MarketObservation, prompt: str) -> tuple[OperatorDecision, dict]:
        entry = {"agent": self.name, "tick": obs.tick, "status": "", "attempts": 0, "latency_s": 0.0,
                 "error": "", "repaired_hubs": "", "plan": "", "rationale": "", "raw_reply": "",
                 "tool_calls": 0, "tool_errors": 0, "tool_bypass": False, "final_was_evaluated": False,
                 "projected_avg_profit": None, "projected_next_profit": None, "projected_equity": None,
                 "tools_used": ""}
        messages: list[dict] = [{"role": "user", "content": prompt}]
        evaluated: list[tuple[dict, dict]] = []   # (allocations by hub, projection)
        nudged, t0 = False, time.time()
        for rnd in range(self.max_tool_rounds + 1 + self.max_retries):
            entry["attempts"] = rnd + 1
            last_round = rnd >= self.max_tool_rounds + self.max_retries
            try:
                resp = self._chat(messages, None if last_round else [COMPARE_SPEC, TOOL_SPEC])
            except Exception as e:
                entry["error"] = f"API {type(e).__name__}: {str(e)[:200]}"
                break
            if resp["tool_calls"]:                                   # ---- the LLM uses the tool
                messages.append(resp.get("raw") or {"role": "assistant", "content": resp["content"] or None,
                                                    "tool_calls": [
                    {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                    for c in resp["tool_calls"]]})
                for c in resp["tool_calls"]:
                    entry["tool_calls"] += 1
                    entry["tools_used"] = (entry.get("tools_used", "") + " " + c["name"]).strip()
                    if c["name"] == "evaluate_plan":
                        result = evaluate_plan_tool(self.model, obs.operator, c["arguments"], self.tool_horizon)
                        if result["ok"]:
                            alloc = {h["hub"]: (h["fleet"], h["price"]) for h in result["plan"]["hubs"]}
                            evaluated.append((alloc, result["plan"]))
                    elif c["name"] == "compare_options":
                        result = compare_options_tool(self.model, obs.operator, c["arguments"], self.tool_horizon)
                        if result["ok"]:
                            evaluated.extend(result["_evaluated"])
                    else:
                        result = {"ok": False,
                                  "error": f"unknown tool '{c['name']}'. Use compare_options or evaluate_plan."}
                    if not result["ok"]:
                        entry["tool_errors"] += 1
                    messages.append({"role": "tool", "tool_call_id": c["id"], "content": to_tool_message(result)})
                continue
            raw = resp["content"]                                    # ---- final answer
            entry["raw_reply"] = (raw or "")[:2000]
            if not evaluated and not nudged and not last_round:      # tool bypass -> remind once
                entry["tool_bypass"] = True
                nudged = True
                messages += [{"role": "assistant", "content": raw or ""},
                             {"role": "user", "content": "You answered without using the tools. "
                                                         "Call compare_options first, then answer."}]
                continue
            try:
                parsed, repaired = self._parse(raw, obs)
            except (ValidationError, ValueError) as e:
                entry["error"] = str(e).replace("\n", " ")[:300]
                messages += [{"role": "assistant", "content": raw or ""},
                             {"role": "user", "content": "YOUR ANSWER WAS INVALID: " + entry["error"]
                                                         + "\nReturn the corrected final JSON object only."}]
                continue
            final = {a.hub: (a.fleet, round(a.price, 1)) for a in parsed.allocations}
            match = next((p for a, p in reversed(evaluated)
                          if all(a.get(h, (None,))[0] == f and abs(a[h][1] - pr) < 0.06 for h, (f, pr) in final.items())),
                         None)
            entry.update(status="ok" if not entry["error"] else "ok_after_retry", plan=parsed.plan,
                         rationale=parsed.rationale, repaired_hubs=",".join(repaired), error="",
                         final_was_evaluated=match is not None,
                         projected_avg_profit=match["avg_profit"] if match else None,
                         projected_next_profit=match["profit_per_tick"][0] if match else None,
                         projected_equity=match["peripheral_equity_ratio_end"] if match else None)
            if repaired:
                entry["status"] += "+repaired"
            entry["latency_s"] = round(time.time() - t0, 2)
            return OperatorDecision(allocations=parsed.allocations, rationale=parsed.rationale), entry

        decision = self.fallback.decide(obs)
        decision.rationale = "FALLBACK (invalid LLM output): " + decision.rationale
        entry.update(status="fallback", rationale=decision.rationale, latency_s=round(time.time() - t0, 2))
        return decision, entry

    def _call(self, msg) -> str:
        """Call the LLM; on API errors (busy 503, rate limit 429, timeout) wait and try again."""
        for k in range(self.api_retries + 1):
            try:
                return msg() if callable(msg) else self.llm(msg)
            except Exception as e:
                self.api_errors += 1
                if k == self.api_retries or getattr(e, "status_code", None) in (400, 401, 403, 404):
                    raise  # last try, or a request error that waiting cannot fix
                wait = suggested_wait_s(e)  # a 429 tells us how long to wait
                if wait is None:
                    wait = self.api_backoff_s * (2 ** k)  # otherwise 5s, 10s, 20s
                wait = min(wait, 90.0) if self.api_backoff_s > 0 else 0.0
                if wait:
                    print(f"   [API {type(e).__name__}: waiting {wait:.0f}s, then retry {k + 1}/{self.api_retries}]",
                          flush=True)
                time.sleep(wait)
        raise RuntimeError("unreachable")

    @staticmethod
    def _parse(raw: str, obs: MarketObservation) -> tuple[LLMResponse, list[str]]:
        resp = LLMResponse.model_validate_json(extract_json(raw))
        valid = {n.hub: n for n in obs.nodes}
        lower = {h.lower(): h for h in valid}
        fixed, seen = [], set()
        for a in resp.allocations:
            hub = a.hub if a.hub in valid else lower.get(a.hub.strip().lower())  # tolerate case/spacing
            if hub is None:
                raise ValueError(f"unknown hub '{a.hub}'. Valid hubs: {', '.join(valid)}")
            if hub in seen:
                raise ValueError(f"hub '{hub}' appears twice")
            seen.add(hub)
            fixed.append(NodeAllocation(hub=hub, fleet=a.fleet, price=a.price))
        missing = [h for h in valid if h not in seen]
        if len(missing) > len(valid) // 2:
            raise ValueError(f"allocations missing for {len(missing)} hubs: {', '.join(missing)}")
        for h in missing:  # keep current settings for forgotten hubs
            n = valid[h]
            fixed.append(NodeAllocation(hub=h, fleet=n.my_fleet, price=max(5.0, n.my_price)))
        resp.allocations = fixed
        return resp, missing

    # ------------------------------------------------------------------ outputs
    def log_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.log)

    def reflection_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.reflection_log)

    def memory_json(self) -> str:
        return json.dumps({"strategy_notes": self.strategy_notes, "episodes": self.memory},
                          indent=2, ensure_ascii=False)
