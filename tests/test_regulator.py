"""Municipal Transit Regulator: deterministic audit rules."""
from mobility_sim import MobilityModel, NodeAllocation, OperatorDecision, SimConfig
from mobility_sim.regulator import RegulatorMonitor, RegulatorRules, audit, scorecard

OPS = ["VeloGrid", "MetroMove"]
COSTS = {"VeloGrid": 35.0, "MetroMove": 45.0}


class Starve:
    """Tiny fleet from tick 3: overload -> service-quality findings."""

    def decide(self, obs):
        f = 50 if obs.tick < 3 else 4
        return OperatorDecision(allocations=[NodeAllocation(hub=n.hub, fleet=f, price=50) for n in obs.nodes])


class Dump:
    """Huge fleet at a very low price: loses money per vehicle while undercutting -> predatory."""

    def decide(self, obs):
        return OperatorDecision(allocations=[NodeAllocation(hub=n.hub, fleet=60, price=12) for n in obs.nodes])


def test_rules_baseline_has_no_high_severity_abuse():
    m = MobilityModel(SimConfig(n_ticks=6)).run()
    f = audit(m.hub_df(), OPS, COSTS)
    assert not f[f.rule.isin(["predatory_pricing", "service_quality"])].operator.eq("VeloGrid").any()
    assert set(f.columns) >= {"tick", "operator", "hub", "rule", "severity", "message"}


def test_service_quality_and_predatory_pricing_are_detected():
    m = MobilityModel(SimConfig(n_ticks=6), policies={"VeloGrid": Starve()}).run()
    f = audit(m.hub_df(), OPS, COSTS)
    assert (f[f.operator == "VeloGrid"].rule == "service_quality").any()
    m2 = MobilityModel(SimConfig(n_ticks=4), policies={"VeloGrid": Dump()}).run()
    f2 = audit(m2.hub_df(), OPS, COSTS)
    pred = f2[(f2.rule == "predatory_pricing") & (f2.operator == "VeloGrid")]
    assert len(pred) and (pred.tick > 1).all()  # entry month excluded


def test_equity_rule_and_scorecard():
    m = MobilityModel(SimConfig(n_ticks=3)).run()
    f = audit(m.hub_df(), OPS, COSTS, RegulatorRules(equity_threshold=0.99))
    assert (f.rule == "peripheral_equity").sum() == 3
    sc = scorecard(f, 3)
    assert {"operator", "rule", "findings", "share_of_ticks"} <= set(sc.columns)


def test_online_monitor_posts_notices_into_observations():
    m = MobilityModel(SimConfig(n_ticks=6), policies={"VeloGrid": Starve()})
    reg = RegulatorMonitor(m)
    notices = []
    for _ in range(6):
        m.step()
        notices += [e for e in m._current_events if e.startswith("REGULATOR NOTICE")]
        reg.after_step()
    assert notices  # high-severity findings reach the operators' observations next tick
    assert len(reg.findings_df()) > 0
