import networkx as nx
import numpy as np
import pytest

from mobility_sim import MobilityModel, OperatorDecision, SimConfig, StaticPolicy
from mobility_sim import metrics as M
from mobility_sim.experiments import run_one
from mobility_sim.network import HUBS, build_transit_graph
from mobility_sim.policies import OperatorPolicy, default_policies


# ---------------------------------------------------------------- transit layer
@pytest.mark.parametrize("topology", ["radial", "small_world"])
def test_transit_graph_requirements(topology):
    G = build_transit_graph(SimConfig(topology=topology))
    assert G.number_of_nodes() >= 8
    assert nx.is_connected(G)
    a_values = {G.nodes[v]["a_v"] for v in G}
    btw = {G.nodes[v]["betweenness"] for v in G}
    assert len(a_values) > 1, "hubs must have heterogeneous baseline demand"
    assert len(btw) > 1, "hubs must have heterogeneous betweenness"
    assert all(G.edges[e]["weight"] > 0 for e in G.edges)


def test_topologies_share_hubs_but_differ_in_structure():
    r = build_transit_graph(SimConfig(topology="radial"))
    s = build_transit_graph(SimConfig(topology="small_world"))
    assert set(r.nodes) == set(s.nodes) == set(HUBS)
    assert nx.is_tree(r)
    assert s.number_of_edges() > r.number_of_edges()
    assert nx.average_clustering(s) > nx.average_clustering(r)
    assert M.transit_metrics(r)["betweenness_centralization"] > M.transit_metrics(s)["betweenness_centralization"]


# ---------------------------------------------------------------- model
@pytest.fixture(scope="module")
def model():
    return MobilityModel(SimConfig(n_ticks=4, n_commuters=600)).run()


def test_runs_and_records(model):
    df = model.model_df()
    assert list(df.tick) == [0, 1, 2, 3, 4]
    assert len(model.hub_df()) == 5 * len(model.hubs)


def test_shares_and_bounds(model):
    df = model.model_df()
    assert np.allclose(df.VeloGrid_share + df.MetroMove_share, 1.0)
    assert ((df.served_share >= 0) & (df.served_share <= 1)).all()


def test_social_network_degree(model):
    degs = [d for _, d in model.social.degree()]
    assert abs(np.mean(degs) - model.cfg.friends_per_commuter) < 1.5
    assert nx.attribute_assortativity_coefficient(model.social, "hub") > 0.2  # spatial homophily


def test_reproducible_with_same_seed():
    a = MobilityModel(SimConfig(n_ticks=3, n_commuters=400, seed=7)).run().model_df()
    b = MobilityModel(SimConfig(n_ticks=3, n_commuters=400, seed=7)).run().model_df()
    assert a.drop(columns=["choice_assortativity"]).equals(b.drop(columns=["choice_assortativity"]))


def test_fleet_cap_enforced():
    hubs = list(build_transit_graph().nodes)
    big = {h: 120 for h in hubs}  # 1,440 each -> 2,880 combined
    pols = {"VeloGrid": StaticPolicy(big, 60.0), "MetroMove": StaticPolicy(big, 70.0)}
    m = MobilityModel(SimConfig(n_ticks=2, n_commuters=400), policies=pols).run()
    assert sum(op.total_fleet for op in m.operators.values()) <= m.cfg.fleet_cap
    assert m.model_df().cap_binding.iloc[-1]


def test_low_income_discount_applied_above_threshold():
    hubs = list(build_transit_graph().nodes)
    pols = {"VeloGrid": StaticPolicy({h: 70 for h in hubs}, 60.0), "MetroMove": StaticPolicy({h: 10 for h in hubs}, 70.0)}
    m = MobilityModel(SimConfig(n_ticks=1, n_commuters=400, surge_pricing=False), policies=pols).run()
    svc = m.service["VeloGrid"]
    assert m.operators["VeloGrid"].total_fleet > m.cfg.discount_threshold
    assert np.allclose(svc["eff_price"][m.low_income], 60.0 * 0.85)
    assert np.allclose(svc["eff_price"][~m.low_income], 60.0)


class _BrokenPolicy:
    def decide(self, obs):
        return {"allocations": [{"hub": "Atlantis", "fleet": 10, "price": 50}]}


class _CrashingPolicy:
    def decide(self, obs):
        raise RuntimeError("LLM timeout")


@pytest.mark.parametrize("policy", [_BrokenPolicy(), _CrashingPolicy()])
def test_invalid_decisions_are_logged_not_fatal(policy):
    m = MobilityModel(SimConfig(n_ticks=2, n_commuters=300), policies={"VeloGrid": policy}).run()
    assert m.operators["VeloGrid"].invalid_decisions == 2
    assert not m.decisions_df().query("operator == 'VeloGrid'").valid.any()


def test_observation_contract(model):
    obs = model.build_observation("VeloGrid")
    assert obs.rival == "MetroMove"
    assert {n.hub for n in obs.nodes} == set(model.hubs)
    assert "hub|periph" in obs.to_prompt_table()
    for p in default_policies().values():
        assert isinstance(p, OperatorPolicy)
        OperatorDecision.model_validate(p.decide(obs).model_dump())


# ---------------------------------------------------------------- metrics
def test_metrics(model):
    hdf = model.hub_df()
    hhi = M.hhi_by_hub(hdf, model.operator_names)
    assert ((hhi.hhi >= 0) & (hhi.hhi <= 10000)).all()
    eq = M.peripheral_access_equity_ratio(hdf, model.operator_names)
    assert (eq > 0).all()
    s = M.run_summary(model)
    assert s["topology"] == "radial"
    assert M.social_metrics(model.social)["modularity"] > 0.2


def test_shock_changes_parameters():
    m = run_one("radial", 0, "shock", n_ticks=7, n_commuters=300)
    assert m.operators["MetroMove"].marginal_cost == 22.0
    assert m.cfg.fleet_cap == 1150
    obs = m.build_observation("VeloGrid")
    assert obs.fleet_cap == 1150
