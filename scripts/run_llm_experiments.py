"""Step 9: multi-run agentic validation x topology sweep (teammates C and D).

    uv run python scripts/run_llm_experiments.py                 # 2 topologies x 3 runs, then analysis
    uv run python scripts/run_llm_experiments.py --analyze-only  # only rebuild tables/figures
    uv run python scripts/run_llm_experiments.py --fake          # offline test, no API

Protocol (assignment section 2.2):
* Multi-run agentic consistency (N >= 3): the full pipeline (LLM strategist + tools +
  critic + Managing Partner) is run N times with IDENTICAL inputs (same topology,
  seed, parameters); only the LLM's own randomness differs. We measure decision
  stability, tool-call accuracy and Pydantic schema compliance.
* Topology sensitivity sweep: the same protocol on the radial and small-world graphs,
  compared with each other and with the rule-based VeloGrid on the same seed.

Runs are resumable: a finished run (folder with a DONE file) is skipped, so if the
API quota runs out you can simply run the command again later.
Outputs: results/llm_experiments/<run folders> and results/llm_experiments/analysis/.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mobility_sim.llm_backend import extract_json  # noqa: E402
from mobility_sim.metrics import coverage, peripheral_access_equity_ratio  # noqa: E402
from mobility_sim.regulator import audit as regulator_audit  # noqa: E402

COSTS = {"VeloGrid": 35.0, "MetroMove": 45.0}

KPIS = ["VeloGrid_profit", "MetroMove_profit", "VeloGrid_share", "consumer_surplus", "total_welfare",
        "coverage", "peripheral_equity_ratio", "mean_hub_hhi", "VeloGrid_wait_min", "VeloGrid_max_hub_load"]
OPS = ["VeloGrid", "MetroMove"]


def folder_name(topology, seed, guardrail, run, max_load=0.0):
    g = f"_g{guardrail:.2f}".replace(".", "") if guardrail > 0 else ""
    if guardrail > 0 and max_load > 0:
        g += f"_s{max_load:.2f}".replace(".", "")
    return f"{topology}_seed{seed}_llm_tools{g}_run{run}"


# ----------------------------------------------------------------------------- running
def run_all(args, out: Path) -> bool:
    import run_llm_episode as ep

    for topo in args.topologies:
        for r in range(1, args.runs + 1):
            folder = out / folder_name(topo, args.seed, args.guardrail, r, args.max_load)
            if (folder / "DONE").exists():
                print(f"[skip] {folder.name} already done")
                continue
            print(f"\n{'=' * 90}\n RUN {r}/{args.runs} | topology={topo} | seed={args.seed}\n{'=' * 90}")
            argv = ["--topology", topo, "--seed", str(args.seed), "--ticks", str(args.ticks),
                    "--guardrail", str(args.guardrail), "--max-load", str(args.max_load),
                    "--tag", f"run{r}", "--out", str(out)]
            if args.fake:
                argv.append("--fake")
            try:
                ep.main(argv)
                log = pd.read_csv(folder / "agent_log.csv")
                if (log.status == "fallback").mean() > 0.5:  # e.g. daily API quota exhausted
                    (folder / "DONE").unlink(missing_ok=True)
                    err = log.error.dropna().astype(str)
                    raise RuntimeError("most decisions fell back to the rules (API problem?): "
                                       + (err.iloc[-1] if len(err) else "unknown error"))
            except KeyboardInterrupt:
                raise
            except Exception as e:  # e.g. daily quota exhausted: stop, keep finished runs
                print(f"\n!! Run stopped: {type(e).__name__}: {str(e)[:300]}")
                print("!! Finished runs are saved. Run the same command again later to continue.")
                return False
    return True


# ----------------------------------------------------------------------------- analysis
def load_runs(out: Path) -> list[dict]:
    runs = []
    import re
    for d in sorted(out.glob("*_run*")):
        if not (d / "DONE").exists() or not re.search(r"_run\d+$", d.name):  # e.g. renamed failed runs
            continue
        topo = "small_world" if d.name.startswith("small_world") else "radial"
        runs.append({
            "dir": d, "topology": topo, "run": int(d.name.rsplit("_run", 1)[1]),
            "log": pd.read_csv(d / "agent_log.csv"),
            "refl": pd.read_csv(d / "reflection_log.csv") if (d / "reflection_log.csv").stat().st_size > 5 else pd.DataFrame(),
            "briefs": pd.read_csv(d / "executive_briefs.csv") if (d / "executive_briefs.csv").exists() else pd.DataFrame(),
            "ts": pd.read_csv(d / "timeseries.csv"), "hub": pd.read_csv(d / "hub_timeseries.csv"),
            "rules_ts": pd.read_csv(d / "rules_timeseries.csv"), "rules_hub": pd.read_csv(d / "rules_hub_timeseries.csv"),
            "summary": pd.read_csv(d / "run_summary.csv"),
        })
    return runs


def agentic_metrics(r: dict) -> dict:
    log, refl, ts = r["log"], r["refl"], r["ts"].set_index("tick")
    n = len(log)
    status = log.status.astype(str)
    ev = log[log.final_was_evaluated.astype(bool)] if "final_was_evaluated" in log else log.iloc[0:0]
    mae = np.nan
    if len(ev):
        proj = ev.set_index("tick")["projected_next_profit"].astype(float)
        mae = float((proj - ts["VeloGrid_profit"].reindex(proj.index)).abs().mean())
    calls = log.tool_calls.sum() if "tool_calls" in log else 0
    return {
        "topology": r["topology"], "run": r["run"],
        "schema_valid_rate": float((status != "fallback").mean()),          # Pydantic-valid LLM decisions
        "first_try_valid_rate": float(status.str.startswith("ok").mul(status.str.replace(r"\+repaired", "", regex=True) == "ok").mean()),
        "repaired_rate": float(status.str.contains("repaired").mean()),
        "fallback_ticks": int((status == "fallback").sum()),
        "critic_valid_rate": float((refl.status == "ok").mean()) if len(refl) else np.nan,
        "tool_calls_per_tick": float(calls / n) if n else np.nan,
        "tool_call_error_rate": float(log.tool_errors.sum() / calls) if calls else np.nan,  # invalid tool calls
        "tool_bypass_rate": float(log.tool_bypass.astype(bool).mean()) if "tool_bypass" in log else np.nan,
        "final_plan_evaluated_rate": float(log.final_was_evaluated.astype(bool).mean()) if "final_was_evaluated" in log else np.nan,
        "tool_forecast_mae_eur": mae,
        "guardrail_fires": int(r["briefs"].guardrail_triggered.astype(bool).sum()) if len(r["briefs"]) else 0,
        "service_guardrail_fires": int(r["briefs"].service_guardrail_triggered.astype(bool).sum())
        if len(r["briefs"]) and "service_guardrail_triggered" in r["briefs"] else 0,
        "mean_latency_s": float(log.latency_s.mean()),
    }


def tick1_plan(r: dict) -> dict | None:
    row = r["log"][r["log"].tick == 1]
    if row.empty or row.status.iloc[0] == "fallback":
        return None
    try:
        a = json.loads(extract_json(str(row.raw_reply.iloc[0])))["allocations"]
        return {x["hub"]: (x["fleet"], x["price"]) for x in a}
    except Exception:
        return None


def stability(runs: list[dict]) -> pd.DataFrame:
    """Decision stability under identical inputs. Tick 1 is the only tick where every run sees exactly
    the same state; afterwards states diverge, so we also report the dispersion of trajectories."""
    rows = []
    for topo in sorted({r["topology"] for r in runs}):
        rs = [r for r in runs if r["topology"] == topo]
        plans = [p for p in (tick1_plan(r) for r in rs) if p]
        hubs = sorted(set().union(*plans)) if plans else []
        fleets = np.array([[p.get(h, (0, 0))[0] for h in hubs] for p in plans], dtype=float)
        prices = np.array([[p.get(h, (0, 0))[1] for h in hubs] for p in plans], dtype=float)
        cos = [float(fleets[i] @ fleets[j] / (np.linalg.norm(fleets[i]) * np.linalg.norm(fleets[j])))
               for i, j in combinations(range(len(plans)), 2)] if len(plans) > 1 else []
        tot = fleets.sum(axis=1) if len(plans) else np.array([])
        fleet_paths = pd.DataFrame({r["run"]: r["ts"].set_index("tick")["VeloGrid_fleet"] for r in rs})
        profit_paths = pd.DataFrame({r["run"]: r["ts"].set_index("tick")["VeloGrid_profit"] for r in rs})
        finals = [r["summary"].query("policy == 'LLM'").iloc[0] for r in rs]
        prof = np.array([f["VeloGrid_profit"] for f in finals])
        rows.append({
            "topology": topo, "runs": len(rs),
            "tick1_total_fleet_mean": tot.mean() if len(tot) else np.nan,
            "tick1_total_fleet_cv": tot.std() / tot.mean() if len(tot) > 1 else np.nan,
            "tick1_mean_price_sd": prices.mean(axis=1).std() if len(prices) > 1 else np.nan,
            "tick1_allocation_cosine_similarity": float(np.mean(cos)) if cos else np.nan,
            "fleet_path_sd_mean": float(fleet_paths.iloc[1:].std(axis=1).mean()),
            "profit_path_sd_mean": float(profit_paths.iloc[1:].std(axis=1).mean()),
            "final_profit_cv": float(prof.std() / prof.mean()) if prof.mean() else np.nan,
        })
    return pd.DataFrame(rows)


def service_kpis(hub: pd.DataFrame, last_k: int = 3) -> dict:
    """Service quality of VeloGrid in the last ticks: rider-weighted wait and worst hub load."""
    t = hub[hub.tick > hub.tick.max() - last_k]
    w = t.VeloGrid_subs.clip(lower=0)
    wait = float((t.VeloGrid_wait * w).sum() / w.sum()) if w.sum() > 0 else np.nan
    return {"VeloGrid_wait_min": wait, "VeloGrid_max_hub_load": float(t.VeloGrid_load.max())}


def outcomes(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        s = r["summary"]
        for pol in ("LLM", "rules"):
            row = s[s.policy == pol].iloc[0]
            svc = service_kpis(r["hub"] if pol == "LLM" else r["rules_hub"])
            rows.append({"topology": r["topology"], "run": r["run"], "policy": pol,
                         **{k: row.get(k) for k in KPIS if k in row.index}, **svc})
    df = pd.DataFrame(rows)
    df = pd.concat([df[df.policy == "LLM"], df[df.policy == "rules"].drop_duplicates("topology")])
    return df


def figures(runs: list[dict], out_fig: Path, guardrail: float) -> None:
    out_fig.mkdir(parents=True, exist_ok=True)
    topos = sorted({r["topology"] for r in runs})
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # 1) trajectories: fleet, profit, equity per topology
    fig, axes = plt.subplots(len(topos), 3, figsize=(15, 4 * len(topos)), squeeze=False)
    for i, topo in enumerate(topos):
        rs = [r for r in runs if r["topology"] == topo]
        for j, r in enumerate(rs):
            ts = r["ts"]
            eq = peripheral_access_equity_ratio(r["hub"], OPS)
            kw = dict(color=colors[j % len(colors)], lw=1.6, label=f"LLM run {r['run']}")
            axes[i, 0].plot(ts.tick, ts.VeloGrid_fleet, **kw)
            axes[i, 1].plot(ts.tick, ts.VeloGrid_profit / 1000, **kw)
            axes[i, 2].plot(eq.index, eq.values, **kw)
        rt = rs[0]["rules_ts"]
        req = peripheral_access_equity_ratio(rs[0]["rules_hub"], OPS)
        kw = dict(color="black", ls="--", lw=1.6, label="rules")
        axes[i, 0].plot(rt.tick, rt.VeloGrid_fleet, **kw)
        axes[i, 1].plot(rt.tick, rt.VeloGrid_profit / 1000, **kw)
        axes[i, 2].plot(req.index, req.values, **kw)
        if guardrail > 0:
            axes[i, 2].axhline(guardrail, color="red", ls=":", lw=1.2, label=f"SDG threshold {guardrail:.2f}")
        for k, t in enumerate(["VeloGrid fleet (vehicles)", "VeloGrid profit (k EUR/month)",
                               "Peripheral Access Equity Ratio"]):
            axes[i, k].set_title(f"{topo}: {t}", fontsize=10)
            axes[i, k].set_xlabel("tick (month)")
            axes[i, k].grid(alpha=0.3)
        axes[i, 2].legend(fontsize=8)
    fig.suptitle("LLM agent: N runs with identical inputs vs rule-based VeloGrid", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_fig / "L1_trajectories_multirun.png", dpi=150)
    plt.close(fig)

    # 2) topology comparison of outcomes (mean +/- sd over runs) vs rules
    oc = outcomes(runs)
    show = [("VeloGrid_profit", "VeloGrid profit (EUR/month)"), ("consumer_surplus", "Consumer surplus (EUR/month)"),
            ("coverage", "Coverage"), ("peripheral_equity_ratio", "Peripheral equity ratio")]
    fig, axes = plt.subplots(1, len(show), figsize=(4 * len(show), 3.8))
    x = np.arange(len(topos))
    for ax, (k, t) in zip(axes, show):
        llm = oc[oc.policy == "LLM"].groupby("topology")[k].agg(["mean", "std"]).reindex(topos)
        rul = oc[oc.policy == "rules"].set_index("topology")[k].reindex(topos)
        ax.bar(x - 0.2, llm["mean"], 0.4, yerr=llm["std"], capsize=4, label="LLM agent (mean ± sd)", color=colors[0])
        ax.bar(x + 0.2, rul.values, 0.4, label="rules", color="0.6")
        if k == "peripheral_equity_ratio" and guardrail > 0:
            ax.axhline(guardrail, color="red", ls=":", lw=1.2)
        ax.set_xticks(x, topos)
        ax.set_title(t, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Topology sweep: radial vs small-world (mean of last 3 ticks)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_fig / "L2_topology_comparison.png", dpi=150)
    plt.close(fig)


def compare_scenarios(results: Path) -> None:
    """If both experiments exist, compare 'equity guardrail only' vs 'equity + service guardrail'."""
    a, b = results / "llm_experiments", results / "llm_experiments_service"
    if not ((a / "analysis").exists() and (b / "analysis").exists()):
        return
    frames = []
    for name, d in (("equity only", a), ("equity + service", b)):
        oc = outcomes(load_runs(d))
        frames.append(oc[oc.policy == "LLM"].assign(scenario=name))
        rules = oc[oc.policy == "rules"]
    allr = pd.concat(frames + [rules.assign(scenario="rules")])
    keys = ["VeloGrid_profit", "consumer_surplus", "coverage", "peripheral_equity_ratio",
            "VeloGrid_wait_min", "VeloGrid_max_hub_load", "total_welfare"]
    tab = allr.groupby(["topology", "scenario"])[keys].agg(["mean", "std"])
    out = results / "scenario_comparison"
    out.mkdir(exist_ok=True)
    tab.to_csv(out / "guardrail_scenarios.csv")
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    order = ["rules", "equity only", "equity + service"]
    topos = sorted(allr.topology.unique())
    x = np.arange(len(topos))
    for ax, k, t in zip(axes, ["VeloGrid_profit", "consumer_surplus", "VeloGrid_wait_min", "coverage"],
                        ["VeloGrid profit", "Consumer surplus", "Rider-weighted wait (min)", "Coverage"]):
        for i, sc in enumerate(order):
            g = allr[allr.scenario == sc].groupby("topology")[k].agg(["mean", "std"]).reindex(topos)
            ax.bar(x + (i - 1) * 0.27, g["mean"], 0.27, yerr=g["std"].fillna(0), capsize=3, label=sc)
        ax.set_xticks(x, topos)
        ax.set_title(t, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Effect of the SDG guardrails (LLM runs, mean ± sd) vs rule-based VeloGrid", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "L3_guardrail_scenarios.png", dpi=150)
    plt.close(fig)
    print(f"\n[4] Guardrail scenarios (saved to {out}):")
    print(tab.xs("mean", axis=1, level=1).round(2).to_string())


def sna_switching(runs: list[dict]) -> pd.DataFrame:
    """Social layer under each policy: why commuters switched (12 ticks), herding (choice assortativity)
    and the worst congestion seen, for every LLM run and the rule-based benchmark on the same seed."""
    rows = []
    for r in runs:
        for pol, ts, hub in (("LLM", r["ts"], r["hub"]), ("rules", r["rules_ts"], r["rules_hub"])):
            exp, wom, rnd = (int(ts[f"switches_{c}"].sum()) for c in ("experience", "word_of_mouth", "random"))
            tot = exp + wom + rnd
            rows.append({
                "topology": r["topology"], "run": r["run"] if pol == "LLM" else "-", "policy": pol,
                "experience_switches": exp, "word_of_mouth_switches": wom, "random_switches": rnd,
                "total_switches": tot,
                "word_of_mouth_share": round(wom / tot, 3) if tot else np.nan,
                "experience_share": round(exp / tot, 3) if tot else np.nan,
                "max_experience_switches_one_tick": int(ts.switches_experience.max()),
                "max_word_of_mouth_switches_one_tick": int(ts.switches_word_of_mouth.max()),
                "choice_assortativity_last3": round(float(ts.choice_assortativity.iloc[-3:].mean()), 3),
                "max_VeloGrid_hub_load_any_tick": round(float(hub.VeloGrid_load.max()), 2),
            })
    df = pd.DataFrame(rows)
    return pd.concat([df[df.policy == "LLM"], df[df.policy == "rules"].drop_duplicates("topology")])


def sna_figure(sna: pd.DataFrame, path: Path) -> None:
    """Stacked bars: switches by cause for each LLM run and the rule-based benchmark, per topology."""
    topos = sorted(sna.topology.unique())
    fig, axes = plt.subplots(1, len(topos), figsize=(6.5 * len(topos), 4), squeeze=False)
    causes = [("experience_switches", "bad experience", "#c0504d"), ("word_of_mouth_switches", "word-of-mouth", "#4f81bd"),
              ("random_switches", "spontaneous review", "#bfbfbf")]
    for ax, topo in zip(axes[0], topos):
        d = sna[sna.topology == topo]
        labels = [("rules" if p == "rules" else f"LLM run {r}") for p, r in zip(d.policy, d.run)]
        bottom = np.zeros(len(d))
        for col, name, color in causes:
            ax.bar(labels, d[col].to_numpy(), bottom=bottom, label=name, color=color)
            bottom += d[col].to_numpy()
        ax.set_title(f"{topo}: commuter switches by cause (12 ticks)", fontsize=10)
        ax.set_ylabel("switches")
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def regulator_table(runs: list[dict]) -> pd.DataFrame:
    """Municipal regulator audit of every run (LLM) and of the rule-based benchmark: VeloGrid findings by rule."""
    rows = []
    for r in runs:
        for pol, hub in (("LLM", r["hub"]), ("rules", r["rules_hub"])):
            f = regulator_audit(hub, OPS, COSTS)
            vg = f[f.operator == "VeloGrid"]
            row = {"topology": r["topology"], "run": r["run"] if pol == "LLM" else "-", "policy": pol}
            for rule in ("dominance", "predatory_pricing", "service_quality"):
                row[f"VeloGrid_{rule}_ticks"] = int(vg[vg.rule == rule].tick.nunique())
            row["peripheral_coverage_ticks"] = int(f[f.rule == "peripheral_coverage"].tick.nunique())
            row["peripheral_equity_breach_ticks"] = int(f[f.rule == "peripheral_equity"].tick.nunique())
            rows.append(row)
    df = pd.DataFrame(rows)
    return pd.concat([df[df.policy == "LLM"], df[df.policy == "rules"].drop_duplicates("topology")])


def analyze(out: Path, guardrail: float) -> None:
    runs = load_runs(out)
    if not runs:
        print("No finished runs to analyse.")
        return
    tab, fig = out / "analysis" / "tables", out / "analysis" / "figures"
    tab.mkdir(parents=True, exist_ok=True)
    am = pd.DataFrame([agentic_metrics(r) for r in runs]).sort_values(["topology", "run"])
    st = stability(runs)
    oc = outcomes(runs)
    am.to_csv(tab / "agentic_metrics_per_run.csv", index=False)
    am.drop(columns="run").groupby("topology").agg(["mean", "std"]).to_csv(tab / "agentic_metrics_summary.csv")
    st.to_csv(tab / "decision_stability.csv", index=False)
    oc.to_csv(tab / "outcomes_per_run.csv", index=False)
    summ = oc[oc.policy == "LLM"].groupby("topology")[KPIS].agg(["mean", "std"])
    summ.to_csv(tab / "outcomes_llm_summary.csv")
    figures(runs, fig, guardrail)
    reg = regulator_table(runs)
    reg.to_csv(tab / "regulator_audit.csv", index=False)
    sna = sna_switching(runs)
    sna.to_csv(tab / "sna_switching.csv", index=False)
    sna_figure(sna, fig / "L4_switching_causes.png")

    pd.set_option("display.width", 200)
    print(f"\n{'#' * 90}\n ANALYSIS of {len(runs)} runs\n{'#' * 90}")
    print("\n[1] Agentic validation per run (schema compliance, tool-call accuracy):")
    print(am.round(3).to_string(index=False))
    print("\n[2] Decision stability under identical inputs:")
    print(st.round(3).T.to_string(header=False))
    print("\n[3] Outcomes, LLM mean (sd) per topology vs rules (mean of last 3 ticks):")
    rules = oc[oc.policy == "rules"].set_index("topology")[KPIS]
    view = pd.DataFrame({f"{t} LLM": [f"{summ.loc[t, (k, 'mean')]:.3f} ({summ.loc[t, (k, 'std')]:.3f})" for k in KPIS]
                         for t in summ.index} | {f"{t} rules": [f"{rules.loc[t, k]:.3f}" for k in KPIS]
                                                 for t in rules.index}, index=KPIS)
    print(view.to_string())
    print("\n[S] Social layer: switching causes, herding and congestion (LLM runs vs rules):")
    print(sna.to_string(index=False))
    print("\n[R] Municipal regulator audit (number of ticks with findings, out of 12):")
    print(reg.to_string(index=False))
    print(f"\nTables: {tab}\nFigures: {fig}")
    compare_scenarios(out.parent)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ticks", type=int, default=12)
    ap.add_argument("--topologies", nargs="+", default=["radial", "small_world"])
    ap.add_argument("--guardrail", type=float, default=0.70)
    ap.add_argument("--max-load", type=float, default=1.5,
                    help="service guardrail (0 = off, i.e. the first experiment: equity guardrail only)")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--out", default=None,
                    help="default: results/llm_experiments (max-load 0) or results/llm_experiments_service (max-load > 0)")
    args = ap.parse_args()
    out = Path(args.out) if args.out else ROOT / "results" / (
        "llm_experiments" if args.max_load <= 0 else "llm_experiments_service")
    out.mkdir(parents=True, exist_ok=True)
    if not args.analyze_only:
        run_all(args, out)
    analyze(out, args.guardrail)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
