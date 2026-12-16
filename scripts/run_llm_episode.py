"""Step 3: one full simulation with VeloGrid decided by the real LLM.

    uv run python scripts/run_llm_episode.py                       # radial, seed 0, 12 ticks
    uv run python scripts/run_llm_episode.py --topology small_world --seed 1
    uv run python scripts/run_llm_episode.py --reflection rules    # step-3 version (no LLM critic)
    uv run python scripts/run_llm_episode.py --no-tools            # step-4 version (no what-if tool)
    uv run python scripts/run_llm_episode.py --guardrail 0.8       # SDG threshold (0 = Managing Partner off)
    uv run python scripts/run_llm_episode.py --fake                # offline, no API (test)

MetroMove keeps the rule policy. The same seed is also run with VeloGrid on rules,
so you can compare "LLM agent vs rule agent" directly.
Saves to results/llm_runs/<topology>_seed<k>_<reflection>/: agent_log.csv (every
decision call), reflection_log.csv (every critic call), memory.json, decisions.csv,
timeseries.csv, summary.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from mobility_sim import MobilityModel, SimConfig  # noqa: E402
from mobility_sim.llm_agent import LLMOperatorAgent  # noqa: E402
from mobility_sim.metrics import run_summary  # noqa: E402


def fake_llm(prompt: str) -> str:
    import json
    if "strategy critic" in prompt:
        return json.dumps({"assessment": "offline", "lesson": "offline lesson", "strategy_notes": ["offline note"]})
    hubs = prompt.split("Use exactly these hub names: ")[1].split(".\n")[0].split(", ")
    return json.dumps({"plan": "offline fake plan", "rationale": "fake",
                       "allocations": [{"hub": h, "fleet": 55, "price": 58.0} for h in hubs]})


def fake_chat(messages, tools=None):
    """Offline function-calling stand-in: evaluates one plan with the tool, then answers."""
    import json
    if tools and not any(m["role"] == "tool" for m in messages):
        hubs = messages[0]["content"].split("Use exactly these hub names: ")[1].split(".\n")[0].split(", ")
        args = {"allocations": [{"hub": h, "fleet": 45, "price": 58.0} for h in hubs]}
        return {"content": "", "tool_calls": [{"id": "c1", "name": "evaluate_plan", "arguments": json.dumps(args)}]}
    return {"content": fake_llm(messages[0]["content"]).replace("55", "45"), "tool_calls": []}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topology", default="radial", choices=["radial", "small_world"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ticks", type=int, default=12)
    ap.add_argument("--reflection", default="llm", choices=["llm", "rules"],
                    help="llm = critic LLM call each tick (step 4); rules = simple deterministic lesson")
    ap.add_argument("--no-tools", action="store_true", help="disable the evaluate_plan what-if tool (step 4)")
    ap.add_argument("--guardrail", type=float, default=0.70,
                    help="SDG guardrail: min Peripheral Access Equity Ratio enforced by the Managing Partner (0 = off)")
    ap.add_argument("--max-load", type=float, default=1.5,
                    help="service guardrail: max projected riders per vehicle-capacity at any hub (0 = off)")
    ap.add_argument("--regulator-notices", action="store_true",
                    help="online Municipal Regulator: post its high-severity findings into the agents' next observation")
    ap.add_argument("--tag", default="", help="suffix for the output folder, to keep different versions apart")
    ap.add_argument("--fake", action="store_true", help="offline fake LLM (no API calls)")
    ap.add_argument("--out", default=str(ROOT / "results" / "llm_runs"))
    args = ap.parse_args(argv)

    if args.fake:
        llm, chat, model_name = fake_llm, fake_chat, "fake"
    else:
        from mobility_sim.llm_backend import llm_settings, make_llm_callable, make_tool_chat
        llm, chat, model_name = make_llm_callable(json_only=True), make_tool_chat(), llm_settings()["model"]
    if args.no_tools:
        chat = None
    tools_tag = "notools" if args.no_tools else "tools"

    cfg = SimConfig(topology=args.topology, seed=args.seed, n_ticks=args.ticks)
    print(f"LLM: {model_name} | topology={args.topology} seed={args.seed} ticks={args.ticks} "
          f"| reflection={args.reflection} | tools={'off' if args.no_tools else 'on'}\n")

    agent = LLMOperatorAgent(llm, name=model_name, reflect_with_llm=args.reflection == "llm", chat=chat)
    t0 = time.time()
    policy = agent
    mp = None
    if args.guardrail > 0:
        from mobility_sim.governance import ManagingPartner
        mp_llm = None if args.fake else make_llm_callable(json_only=True)
        mp = policy = ManagingPartner(agent, equity_threshold=args.guardrail, llm=mp_llm, max_load=args.max_load)
    model = MobilityModel(cfg, policies={"VeloGrid": policy})
    policy.bind(model)
    from mobility_sim.regulator import RegulatorMonitor, audit, scorecard
    regulator = RegulatorMonitor(model) if args.regulator_notices else None
    for _ in range(args.ticks):
        model.step()
        if regulator is not None:
            regulator.after_step()
        e = agent.log[-1]
        row = model.model_df().iloc[-1]
        tc = f"tools {e['tool_calls']}{'!' if e.get('tool_bypass') else ''} | " if "tool_calls" in e else ""
        print(f"tick {e['tick']:2d} | {e['status']:<16s} | {e['latency_s']:5.1f}s | {tc}"
              f"fleet {model.operators['VeloGrid'].total_fleet:4d} | profit {row['VeloGrid_profit']:9.0f} | "
              f"{(e['plan'] or e['rationale'])[:70]}")
        if mp is not None and (mp.briefs[-1].guardrail_triggered or mp.briefs[-1].service_guardrail_triggered):
            b = mp.briefs[-1]
            print(f"         SDG GUARDRAIL: equity {b.equity_ratio_proposed:.2f}->{b.equity_ratio_approved:.2f}"
                  + (f", max hub load {b.max_hub_load_proposed:.2f}->{b.max_hub_load_approved:.2f}"
                     if b.max_hub_load_proposed is not None else "") + f" | {b.action_taken[:110]}")
        if agent.reflection_log and agent.reflection_log[-1]["tick"] == e["tick"]:
            r = agent.reflection_log[-1]
            print(f"         lesson from tick {r['reviewed_tick']}: {r['lesson'][:110]}")
    elapsed = time.time() - t0

    rules = MobilityModel(cfg).run()  # same seed, VeloGrid on rules
    s_llm, s_rules = run_summary(model), run_summary(rules)

    log = agent.log_df()
    counts = log.status.str.replace(r"\+repaired", "", regex=True).value_counts()
    n_llm = int(len(log) - counts.get("fallback", 0))
    print(f"\nDecisions by the LLM: {n_llm}/{len(log)}  (first try: {int(counts.get('ok', 0))}, "
          f"after retry: {int(counts.get('ok_after_retry', 0))}, fallback: {int(counts.get('fallback', 0))}, "
          f"with repaired hubs: {int(log.status.str.contains('repaired').sum())})")
    refl = agent.reflection_df()
    if args.reflection == "llm" and len(refl):
        print(f"Critic reflections valid: {int((refl.status == 'ok').sum())}/{len(refl)}")
    if "tool_calls" in log:
        ev = log[log.final_was_evaluated.astype(bool)]
        actual = model.model_df().set_index("tick")["VeloGrid_profit"]
        print(f"Tool calls: {int(log.tool_calls.sum())} ({log.tool_calls.mean():.1f}/tick), invalid: "
              f"{int(log.tool_errors.sum())}, answers without tool (bypass): {int(log.tool_bypass.sum())}, "
              f"final plan = a plan the tool evaluated: {len(ev)}/{len(log)}")
        if len(ev):
            proj = ev.set_index("tick")["projected_next_profit"].astype(float)
            err = (proj - actual.reindex(proj.index)).abs()
            print(f"Tool forecast of this month's profit vs real: mean absolute error {err.mean():.0f} EUR "
                  f"(differences come from the rival changing its plan and random commuter behaviour)")
    if mp is not None:
        b = mp.briefs_df()
        trig = b[b.guardrail_triggered]
        poe = b[b.guardrail_triggered | b.service_guardrail_triggered].price_of_equity.dropna()
        strig = b[b.service_guardrail_triggered]
        print(f"SDG guardrail (equity >= {args.guardrail:.2f}): fired {len(trig)}/{len(b)} ticks"
              + (f" | service guardrail (load <= {args.max_load:.2f}): fired {len(strig)}/{len(b)} ticks, "
                 f"{int(b.vehicles_added_for_service.sum())} vehicles added" if args.max_load > 0 else "")
              + (f" | avg price of guardrails {poe.mean():.0f} EUR/month (projected)" if len(poe) else ""))
    costs = {n: op.marginal_cost for n, op in model.operators.items()}
    reg_llm = audit(model.hub_df(), model.operator_names, costs)
    reg_rules = audit(rules.hub_df(), rules.operator_names, costs)
    vg = lambda f: f[f.operator == "VeloGrid"].rule.value_counts().to_dict()  # noqa: E731
    print(f"Municipal regulator audit, VeloGrid findings: LLM {vg(reg_llm) or 'none'} | rules {vg(reg_rules) or 'none'}")
    print(f"API busy/rate-limit errors absorbed by waiting and retrying: {agent.api_errors}")
    print(f"Time: {elapsed:.0f}s total, {log.latency_s.mean():.1f}s per decision\n")

    keys = ["VeloGrid_profit", "MetroMove_profit", "VeloGrid_share", "consumer_surplus",
            "coverage", "peripheral_equity_ratio", "mean_hub_hhi"]
    comp = pd.DataFrame({"VeloGrid=LLM": [s_llm.get(k) for k in keys],
                         "VeloGrid=rules": [s_rules.get(k) for k in keys]}, index=keys)
    print("Results (mean of last 3 ticks):")
    print(comp.round(3).to_string())

    print("\nFinal strategy notes (long-term memory):")
    for n in agent.strategy_notes or ["(none)"]:
        print(f"  - {n}")

    gtag = f"_g{args.guardrail:.2f}".replace(".", "") if args.guardrail > 0 else ""
    if args.guardrail > 0 and args.max_load > 0:
        gtag += f"_s{args.max_load:.2f}".replace(".", "")
    if args.regulator_notices:
        gtag += "_reg"
    folder = f"{args.topology}_seed{args.seed}_{args.reflection}_{tools_tag}{gtag}" + (f"_{args.tag}" if args.tag else "")
    out = Path(args.out) / folder
    out.mkdir(parents=True, exist_ok=True)
    log.to_csv(out / "agent_log.csv", index=False)
    if mp is not None:
        mp.briefs_df().to_csv(out / "executive_briefs.csv", index=False)
        (out / "executive_briefs.jsonl").write_text(
            "\n".join(b.model_dump_json() for b in mp.briefs), encoding="utf-8")
    refl.to_csv(out / "reflection_log.csv", index=False)
    (out / "memory.json").write_text(agent.memory_json(), encoding="utf-8")
    model.decisions_df().to_csv(out / "decisions.csv", index=False)
    model.model_df().to_csv(out / "timeseries.csv", index=False)
    model.hub_df().to_csv(out / "hub_timeseries.csv", index=False)
    pd.concat([reg_llm.assign(policy="LLM"), reg_rules.assign(policy="rules")]).to_csv(
        out / "regulator_findings.csv", index=False)
    rules.model_df().to_csv(out / "rules_timeseries.csv", index=False)
    rules.hub_df().to_csv(out / "rules_hub_timeseries.csv", index=False)
    pd.DataFrame([dict(s_llm, policy="LLM"), dict(s_rules, policy="rules")]).to_csv(out / "run_summary.csv", index=False)
    comp.assign(model=model_name, topology=args.topology, seed=args.seed, reflection=args.reflection,
                tools=not args.no_tools,
                guardrail=args.guardrail, max_load=args.max_load).to_csv(out / "summary.csv")
    print(f"\nSaved to {out}")
    (out / "DONE").write_text("ok", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
