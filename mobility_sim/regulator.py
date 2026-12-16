"""Municipal Transit Regulator (assignment 2.2: governance & policy layer).

A deterministic auditor: no LLM, so every finding is reproducible and explainable.
It reads the simulation's hub-level records (``model.hub_df()`` or the saved
``hub_timeseries.csv``) and checks, per tick, hub and operator:

1. MARKET CONCENTRATION - dominant position at a hub. In a duopoly the HHI can never
   fall below 5,000 (50/50 split), so the usual 2,500 "highly concentrated" line is
   meaningless here; we flag a hub when one operator holds >= ``dominance_share``
   of its riders (HHI >= 10,000 * (s^2 + (1-s)^2), i.e. ~6,800 for s = 0.8).
2. PREDATORY PRICING at high-centrality transfer hubs (top betweenness quartile):
   an Areeda-Turner-style test adapted to per-vehicle costs - the operator's revenue
   per vehicle at that hub is below its marginal cost per vehicle (it loses money
   there) WHILE pricing >= ``undercut`` below the rival (entry month excluded).
3. PERIPHERAL SERVICE COVERAGE (SDG 10/11): peripheral hubs with fewer than
   ``min_per_1000`` accessible vehicles per 1,000 residents, and the city-wide
   Peripheral Access Equity Ratio below ``equity_threshold``.
4. SERVICE QUALITY / SURGE EXPLOITATION: an operator's hub load above ``max_load``
   (riders per vehicle capacity) or average wait above ``max_wait_min``.

Use it offline (``audit(hub_df, ...)``) or online (``RegulatorMonitor``), which posts
the findings as notices into the next tick's ``obs.events`` (seen by LLM agents).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .metrics import peripheral_access_equity_ratio


@dataclass
class RegulatorRules:
    dominance_share: float = 0.80
    undercut: float = 0.15
    centrality_quantile: float = 0.75
    min_per_1000: float = 200.0
    equity_threshold: float = 0.70
    max_load: float = 1.5
    max_wait_min: float = 10.0
    entry_grace_ticks: int = 1   # a new entrant's first month is not judged as predatory


SEVERITY = {"predatory_pricing": "high", "service_quality": "high", "peripheral_equity": "high",
            "peripheral_coverage": "medium", "dominance": "medium"}


def audit(hub_df: pd.DataFrame, operators: list[str], marginal_costs: dict[str, float],
          rules: RegulatorRules | None = None) -> pd.DataFrame:
    """All findings, one row each: tick, operator, hub, rule, severity, value, limit, message."""
    r = rules or RegulatorRules()
    df = hub_df[hub_df.tick > 0].copy()
    out: list[dict] = []

    def add(tick, op, hub, rule, value, limit, msg):
        out.append({"tick": int(tick), "operator": op, "hub": hub, "rule": rule, "severity": SEVERITY[rule],
                    "value": round(float(value), 3), "limit": limit, "message": msg})

    central_cut = df.groupby("tick").betweenness.transform(lambda s: s.quantile(r.centrality_quantile))
    df["high_centrality"] = df.betweenness >= central_cut
    subs = df[[f"{o}_subs" for o in operators]].clip(lower=0)
    tot = subs.sum(axis=1)

    for o in operators:
        rival = [x for x in operators if x != o][0]
        share = np.where(tot > 0, df[f"{o}_subs"].clip(lower=0) / tot.replace(0, np.nan), 0.0)
        c = marginal_costs[o]
        rev_per_vehicle = np.where(df[f"{o}_fleet"] > 0,
                                   df[f"{o}_eff_price"] * df[f"{o}_subs"] / df[f"{o}_fleet"].replace(0, np.nan), np.inf)
        for i, row in enumerate(df.itertuples(index=False)):
            t, hub = row.tick, row.hub
            # 1. dominance
            if tot.iloc[i] > 0 and share[i] >= r.dominance_share:
                add(t, o, hub, "dominance", share[i], r.dominance_share,
                    f"{o} holds {share[i]:.0%} of riders at {hub} (dominant position)")
            fleet = getattr(row, f"{o}_fleet")
            price, rprice = getattr(row, f"{o}_price"), getattr(row, f"{rival}_price")
            # 2. predatory pricing at transfer hubs
            if t > r.entry_grace_ticks and row.high_centrality and fleet > 0 and rprice > 0 and price <= (1 - r.undercut) * rprice \
                    and rev_per_vehicle[i] < c:
                add(t, o, hub, "predatory_pricing", rev_per_vehicle[i], c,
                    f"{o} prices {price:.1f} EUR vs rival {rprice:.1f} at transfer hub {hub} while earning "
                    f"{rev_per_vehicle[i]:.1f} EUR per vehicle < marginal cost {c:.0f}")
            # 4. service quality
            load, wait = getattr(row, f"{o}_load"), getattr(row, f"{o}_wait")
            if getattr(row, f"{o}_subs") > 0 and ((pd.notna(load) and load > r.max_load) or wait > r.max_wait_min):
                add(t, o, hub, "service_quality", load if pd.notna(load) else np.nan, r.max_load,
                    f"{o} at {hub}: load {load:.2f}, wait {wait:.0f} min (limits {r.max_load} / {r.max_wait_min:.0f} min)")

    # 3. peripheral coverage (market-wide, not per operator)
    acc = sum(df[f"{o}_accessible_fleet"] for o in operators)
    per1000 = 1000 * acc / df.population
    for row, v in zip(df.itertuples(index=False), per1000):
        if row.peripheral and v < r.min_per_1000:
            add(row.tick, "market", row.hub, "peripheral_coverage", v, r.min_per_1000,
                f"peripheral hub {row.hub}: {v:.0f} accessible vehicles per 1,000 residents < {r.min_per_1000:.0f}")
    eq = peripheral_access_equity_ratio(hub_df, operators)
    for t, v in eq.items():
        if t > 0 and v < r.equity_threshold:
            add(t, "market", "ALL", "peripheral_equity", v, r.equity_threshold,
                f"Peripheral Access Equity Ratio {v:.3f} < {r.equity_threshold:.2f}")
    cols = ["tick", "operator", "hub", "rule", "severity", "value", "limit", "message"]
    return pd.DataFrame(out, columns=cols).sort_values(["tick", "rule", "operator", "hub"]).reset_index(drop=True)


def scorecard(findings: pd.DataFrame, n_ticks: int) -> pd.DataFrame:
    """Findings per operator and rule (counts, and share of ticks with at least one finding)."""
    if findings.empty:
        return pd.DataFrame(columns=["operator", "rule", "findings", "ticks_flagged", "share_of_ticks"])
    g = findings.groupby(["operator", "rule"])
    sc = pd.DataFrame({"findings": g.size(), "ticks_flagged": g.tick.nunique()}).reset_index()
    sc["share_of_ticks"] = (sc.ticks_flagged / n_ticks).round(3)
    return sc


class RegulatorMonitor:
    """Online regulator: after each tick, audits it and posts notices for the next tick.

        reg = RegulatorMonitor(model)
        for _ in range(n): model.step(); reg.after_step()
    """

    def __init__(self, model, rules: RegulatorRules | None = None, max_notices: int = 4):
        self.model = model
        self.rules = rules or RegulatorRules(equity_threshold=0.70)
        self.max_notices = max_notices
        self.findings: list[pd.DataFrame] = []

    def after_step(self) -> pd.DataFrame:
        m = self.model
        hub = m.hub_df()
        costs = {name: op.marginal_cost for name, op in m.operators.items()}
        f = audit(hub[hub.tick == m.tick], m.operator_names, costs, self.rules)
        self.findings.append(f)
        high = f[f.severity == "high"]
        for msg in high.message.head(self.max_notices):
            m.add_shock(m.tick + 1, f"REGULATOR NOTICE: {msg}", None)
        return f

    def findings_df(self) -> pd.DataFrame:
        return pd.concat(self.findings, ignore_index=True) if self.findings else audit(
            self.model.hub_df().iloc[0:0], self.model.operator_names, {}, self.rules)

    def rules_dict(self) -> dict:
        return asdict(self.rules)
