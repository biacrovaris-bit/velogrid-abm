"""Reusable experiment helpers: scenarios, topology sweep, multi-seed runs.

``policy_factory`` lets the agentic-layer teammate plug LLM agents into the very
same sweep: it is called once per run and must return {"VeloGrid": policy, ...}.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from . import metrics as M
from .config import SimConfig
from .model import MobilityModel
from .policies import OperatorPolicy

SHOCK_TICK = 6


def subsidy_and_cap_shock(model: MobilityModel) -> None:
    """Class shock: MetroMove green subsidy (c2 45 -> 22) and fleet cap 1400 -> 1150."""
    model.operators["MetroMove"].marginal_cost = 22.0
    model.cfg.fleet_cap = 1150


SCENARIOS: dict[str, list[tuple[int, str, Callable[[MobilityModel], None] | None]]] = {
    "baseline": [],
    "shock": [(SHOCK_TICK,
               "BREAKING: MetroMove received a green-fleet subsidy (marginal cost 45 -> 22 EUR) and the "
               "city tightened the combined fleet cap from 1,400 to 1,150 vehicles.",
               subsidy_and_cap_shock)],
}


def run_one(
    topology: str,
    seed: int,
    scenario: str = "baseline",
    n_ticks: int = 12,
    policy_factory: Callable[[], dict[str, OperatorPolicy]] | None = None,
    **cfg_overrides,
) -> MobilityModel:
    cfg = SimConfig(topology=topology, seed=seed, n_ticks=n_ticks, **cfg_overrides)
    model = MobilityModel(cfg, policies=policy_factory() if policy_factory else None)
    for tick, msg, effect in SCENARIOS[scenario]:
        model.add_shock(tick, msg, effect)
    return model.run()


def sweep(
    topologies=("radial", "small_world"),
    seeds=range(5),
    scenario: str = "baseline",
    **kwargs,
) -> dict[str, pd.DataFrame | dict]:
    models, summaries, mdfs, hdfs, eqs, casc = {}, [], [], [], [], []
    for t in topologies:
        for s in seeds:
            m = run_one(t, s, scenario, **kwargs)
            models[(t, s)] = m
            summaries.append({**M.run_summary(m), "scenario": scenario})
            mdf = m.model_df().assign(scenario=scenario)
            hdf = m.hub_df().assign(scenario=scenario)
            mdfs.append(mdf)
            hdfs.append(hdf)
            eq = M.peripheral_access_equity_ratio(hdf, m.operator_names).reset_index()
            eqs.append(eq.assign(topology=t, seed=s, scenario=scenario))
            c = M.switching_cascades(m)
            casc.append(c.assign(topology=t, seed=s, scenario=scenario))
    return {
        "models": models,
        "summary": pd.DataFrame(summaries),
        "model_df": pd.concat(mdfs, ignore_index=True),
        "hub_df": pd.concat(hdfs, ignore_index=True),
        "equity": pd.concat(eqs, ignore_index=True),
        "cascades": pd.concat(casc, ignore_index=True),
    }
