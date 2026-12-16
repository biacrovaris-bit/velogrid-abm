"""Municipal Transit Regulator: audit saved runs (no API calls).

    uv run python scripts/run_regulator_audit.py results/llm_experiments/radial_seed0_llm_tools_g070_run3
    uv run python scripts/run_regulator_audit.py results/llm_experiments          # every run in the folder
    uv run python scripts/run_regulator_audit.py results/tables/baseline_hub_timeseries.csv   # rule-based sweep

Writes regulator_findings.csv and regulator_scorecard.csv next to each audited run.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from mobility_sim.regulator import RegulatorRules, audit, scorecard  # noqa: E402

OPS = ["VeloGrid", "MetroMove"]
COSTS = {"VeloGrid": 35.0, "MetroMove": 45.0}


def audit_frame(hub: pd.DataFrame, label: str, out_dir: Path, rules: RegulatorRules) -> pd.DataFrame:
    groups = hub.groupby(["topology", "seed"]) if {"topology", "seed"} <= set(hub.columns) and \
        hub[["topology", "seed"]].drop_duplicates().shape[0] > 1 else [((None, None), hub)]
    all_f = []
    for (topo, seed), h in groups:
        f = audit(h, OPS, COSTS, rules)
        if topo is not None:
            f = f.assign(topology=topo, seed=seed)
        all_f.append(f)
    f = pd.concat(all_f, ignore_index=True)
    n_ticks = int(hub.tick.max())
    sc = scorecard(f, n_ticks)
    f.to_csv(out_dir / "regulator_findings.csv", index=False)
    sc.to_csv(out_dir / "regulator_scorecard.csv", index=False)
    print(f"\n=== {label}  ({len(f)} findings)")
    print(sc.to_string(index=False) if len(sc) else "no findings")
    high = f[f.severity == "high"]
    for msg in high.message.head(3):
        print("   e.g.", msg)
    return f


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    rules = RegulatorRules()
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.is_file():
            audit_frame(pd.read_csv(p), p.name, p.parent, rules)
        elif (p / "hub_timeseries.csv").exists():
            audit_frame(pd.read_csv(p / "hub_timeseries.csv"), p.name, p, rules)
        else:
            for d in sorted(x for x in p.iterdir() if (x / "hub_timeseries.csv").exists()):
                audit_frame(pd.read_csv(d / "hub_timeseries.csv"), d.name, d, rules)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
