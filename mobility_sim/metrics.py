"""Network (SNA) and market metrics.

Transit layer   : density, clustering, path lengths, centralization, per-hub centralities.
Social layer    : degree, clustering, Louvain communities & modularity, homophily by hub,
                  choice assortativity (herding), switching cascades.
Market          : HHI per hub, coverage, consumer surplus, Peripheral Access Equity Ratio (SDG 10/11).
"""
from __future__ import annotations

import random
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import pandas as pd

if TYPE_CHECKING:  # pragma: no cover
    from .model import MobilityModel


# ----------------------------------------------------------------------------- transit layer
def _freeman_centralization(values: dict, max_sum: float) -> float:
    vmax = max(values.values())
    return sum(vmax - v for v in values.values()) / max_sum if max_sum else 0.0


def transit_metrics(G: nx.Graph) -> dict:
    n = G.number_of_nodes()
    deg = nx.degree_centrality(G)
    btw = nx.betweenness_centrality(G, weight="weight", normalized=True)
    return {
        "topology": G.graph.get("topology"),
        "hubs": n,
        "corridors": G.number_of_edges(),
        "density": nx.density(G),
        "avg_clustering": nx.average_clustering(G),
        "avg_path_hops": nx.average_shortest_path_length(G),
        "avg_travel_time_min": nx.average_shortest_path_length(G, weight="weight"),
        "diameter_hops": nx.diameter(G),
        # Freeman centralization: 1 = perfect star, 0 = all hubs equal
        "degree_centralization": _freeman_centralization(deg, n - 2),
        "betweenness_centralization": _freeman_centralization(btw, n - 1),
    }


def transit_node_table(G: nx.Graph) -> pd.DataFrame:
    rows = []
    for v, d in G.nodes(data=True):
        rows.append({
            "hub": v, "income": d["income"], "a_v": d["a_v"], "peripheral": d["peripheral"],
            "dist_to_centre_km": d["dist_to_centre_km"], "degree": G.degree(v),
            "betweenness": d["betweenness"], "closeness": d["closeness"],
        })
    return pd.DataFrame(rows).sort_values("betweenness", ascending=False)


# ----------------------------------------------------------------------------- social layer
def social_metrics(S: nx.Graph, sample_paths: int = 300, seed: int = 0) -> dict:
    degs = [d for _, d in S.degree()]
    comms = nx.community.louvain_communities(S, seed=seed)
    rng = random.Random(seed)
    nodes = list(S.nodes)
    giant = S.subgraph(max(nx.connected_components(S), key=len))
    gnodes = list(giant.nodes)
    lengths = []
    for _ in range(sample_paths):  # sampled average path length (exact is O(n^2))
        a, b = rng.sample(gnodes, 2)
        lengths.append(nx.shortest_path_length(giant, a, b))
    return {
        "commuters": len(nodes),
        "ties": S.number_of_edges(),
        "mean_degree": float(np.mean(degs)),
        "max_degree": int(np.max(degs)),
        "avg_clustering": nx.average_clustering(S),
        "giant_component_share": giant.number_of_nodes() / len(nodes),
        "avg_path_length_sampled": float(np.mean(lengths)),
        "louvain_communities": len(comms),
        "modularity": nx.community.modularity(S, comms),
        "hub_homophily": nx.attribute_assortativity_coefficient(S, "hub"),
    }


def switching_cascades(model: "MobilityModel") -> pd.DataFrame:
    """Cascade = connected group of friends who switched to the same option in the same tick."""
    sw = model.switches_df()
    rows = []
    for (tick, to), g in sw.groupby(["tick", "to"]):
        sub = model.social.subgraph(g["commuter"].tolist())
        for comp in nx.connected_components(sub):
            causes = g[g["commuter"].isin(comp)]["cause"].value_counts().to_dict()
            rows.append({"tick": tick, "to": to, "size": len(comp), **{f"n_{k}": v for k, v in causes.items()}})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- market / SDG
def hhi_by_hub(hub_df: pd.DataFrame, operators: list[str]) -> pd.DataFrame:
    subs = hub_df[[f"{o}_subs" for o in operators]].to_numpy()
    tot = subs.sum(axis=1, keepdims=True)
    shares = np.divide(subs, tot, out=np.zeros_like(subs), where=tot > 0)
    out = hub_df[["tick", "hub", "peripheral", "betweenness"]].copy()
    out["hhi"] = (10000 * shares**2).sum(axis=1)
    return out


def peripheral_access_equity_ratio(hub_df: pd.DataFrame, operators: list[str]) -> pd.Series:
    """SDG indicator (per tick): accessible vehicles per 1,000 residents in peripheral hubs
    divided by the same quantity in central hubs. 1.0 = parity; < 1 = periphery under-served."""
    df = hub_df.copy()
    df["acc"] = sum(df[f"{o}_accessible_fleet"] for o in operators)

    def ratio(g: pd.DataFrame) -> float:
        per = g[g.peripheral]
        cen = g[~g.peripheral]
        per_pc = per["acc"].sum() / per["population"].sum()
        cen_pc = cen["acc"].sum() / cen["population"].sum()
        return per_pc / cen_pc if cen_pc > 0 else float("nan")

    return df.groupby("tick")[["acc", "population", "peripheral"]].apply(ratio).rename("peripheral_equity_ratio")


def coverage(hub_df: pd.DataFrame, operators: list[str], min_per_1000: float = 200.0) -> pd.Series:
    """Share of residents living at hubs with at least ``min_per_1000`` accessible vehicles per 1,000 residents."""
    df = hub_df.copy()
    df["acc_per_1000"] = 1000 * sum(df[f"{o}_accessible_fleet"] for o in operators) / df["population"]
    df["covered_pop"] = np.where(df["acc_per_1000"] >= min_per_1000, df["population"], 0.0)
    g = df.groupby("tick")
    return (g["covered_pop"].sum() / g["population"].sum()).rename("coverage")


def run_summary(model: "MobilityModel", last_k: int = 3) -> dict:
    """KPIs averaged over the last ``last_k`` ticks (quasi-equilibrium) for sweeps."""
    ops = model.operator_names
    mdf = model.model_df()
    hdf = model.hub_df()
    eq = peripheral_access_equity_ratio(hdf, ops)
    cov = coverage(hdf, ops)
    hhi = hhi_by_hub(hdf, ops)
    tail = mdf[mdf.tick > mdf.tick.max() - last_k]
    tail_ticks = tail.tick
    out = {
        "topology": model.cfg.topology, "seed": model.cfg.seed,
        "consumer_surplus": tail["consumer_surplus"].mean(),
        "total_welfare": tail["total_welfare"].mean(),
        "served_share": tail["served_share"].mean(),
        "coverage": cov.loc[tail_ticks].mean(),
        "peripheral_equity_ratio": eq.loc[tail_ticks].mean(),
        "mean_hub_hhi": hhi[hhi.tick.isin(tail_ticks)]["hhi"].mean(),
        "peripheral_hub_hhi": hhi[hhi.tick.isin(tail_ticks) & hhi.peripheral]["hhi"].mean(),
        "choice_assortativity": tail["choice_assortativity"].mean(),
        "total_switches": int(mdf[["switches_experience", "switches_word_of_mouth", "switches_random"]].sum().sum()),
        "wom_switches": int(mdf["switches_word_of_mouth"].sum()),
        "experience_switches": int(mdf["switches_experience"].sum()),
        "cap_binding_ticks": int(mdf["cap_binding"].sum()),
    }
    for o in ops:
        out[f"{o}_profit"] = tail[f"{o}_profit"].mean()
        out[f"{o}_share"] = tail[f"{o}_share"].mean()
        out[f"{o}_mean_price"] = tail[f"{o}_mean_price"].mean()
        out[f"{o}_invalid_decisions"] = model.operators[o].invalid_decisions
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in out.items()}
