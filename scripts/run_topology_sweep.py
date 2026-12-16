"""Topology sensitivity sweep (radial vs small-world) under baseline and shock scenarios.

Usage:  python scripts/run_topology_sweep.py [--seeds 5] [--ticks 12] [--out results]
Writes CSV tables to <out>/tables and PNG figures to <out>/figures.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from mobility_sim import metrics as M  # noqa: E402
from mobility_sim import viz as V  # noqa: E402
from mobility_sim.config import SimConfig  # noqa: E402
from mobility_sim.experiments import SHOCK_TICK, sweep  # noqa: E402
from mobility_sim.network import build_transit_graph  # noqa: E402

KPI_COLS = ["VeloGrid_profit", "MetroMove_profit", "VeloGrid_share", "consumer_surplus", "total_welfare",
            "served_share", "coverage", "peripheral_equity_ratio", "mean_hub_hhi", "peripheral_hub_hhi",
            "choice_assortativity", "wom_switches", "experience_switches", "cap_binding_ticks"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--ticks", type=int, default=12)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    # ---- static network analysis of both transit topologies
    graphs = {t: build_transit_graph(SimConfig(topology=t)) for t in ("radial", "small_world")}
    pd.DataFrame([M.transit_metrics(G) for G in graphs.values()]).to_csv(out / "tables/transit_metrics.csv", index=False)
    pd.concat([M.transit_node_table(G).assign(topology=t) for t, G in graphs.items()]).to_csv(
        out / "tables/transit_hub_centrality.csv", index=False)
    V.fig_topologies(graphs, out / "figures/01_transit_topologies.png")

    all_summary = []
    for scenario in ("baseline", "shock"):
        res = sweep(seeds=range(args.seeds), scenario=scenario, n_ticks=args.ticks)
        summ = res["summary"]
        all_summary.append(summ)
        res["model_df"].to_csv(out / f"tables/{scenario}_timeseries.csv", index=False)
        res["hub_df"].to_csv(out / f"tables/{scenario}_hub_timeseries.csv", index=False)
        res["equity"].to_csv(out / f"tables/{scenario}_equity.csv", index=False)
        res["cascades"].to_csv(out / f"tables/{scenario}_cascades.csv", index=False)

        label = "Baseline" if scenario == "baseline" else f"Subsidy & cap shock at tick {SHOCK_TICK}"
        V.fig_timeseries(res["model_df"], res["equity"], out / f"figures/02_{scenario}_timeseries.png",
                         title=label, shock_tick=SHOCK_TICK if scenario == "shock" else None)
        V.fig_topology_bars(summ, out / f"figures/03_{scenario}_topology_comparison.png", title=label)
        V.fig_switching(res["model_df"], out / f"figures/04_{scenario}_switching_causes.png",
                        title=f"Why commuters switch — {label.lower()}")

        if scenario == "baseline":
            m = res["models"][("radial", 0)]
            V.fig_social_network(m, out / "figures/05_social_network_sample.png")
            V.fig_social_structure(m, M.switching_cascades(m), out / "figures/06_social_structure.png")
            social = pd.DataFrame([{**M.social_metrics(res["models"][(t, 0)].social), "topology": t}
                                   for t in ("radial", "small_world")])
            social.to_csv(out / "tables/social_network_metrics.csv", index=False)
            h = res["hub_df"]
            last = h[h.tick == h.tick.max()].copy()
            last["access_per_1000"] = 1000 * (last.VeloGrid_accessible_fleet + last.MetroMove_accessible_fleet) / last.population
            last = last.groupby(["topology", "hub", "peripheral"], as_index=False)[["betweenness", "access_per_1000"]].mean()
            last.to_csv(out / "tables/baseline_hub_access_last_tick.csv", index=False)
            V.fig_hub_access(last, out / "figures/07_hub_access_vs_betweenness.png")

    summary = pd.concat(all_summary, ignore_index=True)
    summary.to_csv(out / "tables/run_summaries.csv", index=False)
    agg = summary.groupby(["scenario", "topology"])[KPI_COLS].agg(["mean", "std"]).round(3)
    agg.to_csv(out / "tables/topology_comparison.csv")
    print(summary.groupby(["scenario", "topology"])[KPI_COLS].mean().round(2).T.to_string())
    print(f"\nWrote tables and figures to {out.resolve()}")


if __name__ == "__main__":
    main()
