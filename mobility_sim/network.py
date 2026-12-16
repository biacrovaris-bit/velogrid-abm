"""Layer 1 — Urban transit graph G = (V, E).

Hubs are fixed places in Porto-North with their own population, income level
and willingness-to-pay index a_v. Only the *corridors* (edges) change between
topologies, so topology comparisons are fair: same city, different wiring.

Topologies
----------
radial       Sparse hub-and-spoke tree: every hub links to the nearest hub that
             is closer to the centre (Trindade). High betweenness concentrates
             on a few transfer hubs.
small_world  Dense spatial mesh: every hub links to its k nearest neighbours,
             plus random long-range shortcuts with probability p
             (Watts–Strogatz / Kleinberg style on real coordinates).

Edge weight = travel time in minutes (distance-based), used for weighted
shortest paths and centralities.
"""
from __future__ import annotations

import math
import random

import networkx as nx

from .config import SimConfig

# name: (x_km, y_km relative to Trindade, population_weight, income)
HUBS: dict[str, tuple[float, float, float, str]] = {
    "Trindade":         (0.0, 0.0, 1.6, "mid"),
    "Bolhao":           (0.6, 0.3, 1.3, "mid"),
    "Boavista":         (-2.5, 0.5, 1.4, "high"),
    "Asprela":          (1.5, 3.0, 1.2, "mid"),
    "Campanha":         (2.5, -0.5, 1.0, "low"),
    "Matosinhos":       (-5.5, 2.0, 1.1, "mid"),
    "Senhora da Hora":  (-3.5, 3.5, 0.9, "mid"),
    "Maia":             (-1.0, 8.0, 0.9, "mid"),
    "Pedroucos":        (0.5, 5.0, 0.7, "low"),
    "Rio Tinto":        (5.0, 1.5, 0.9, "low"),
    "Gondomar":         (6.5, -1.0, 0.8, "low"),
    "Ermesinde":        (3.0, 7.0, 0.7, "low"),
}

CENTRE = "Trindade"
# Willingness-to-pay index a_v (EUR/month), class baseline a = 140 for a mid-income hub.
A_BY_INCOME = {"high": 160.0, "mid": 140.0, "low": 110.0}
PERIPHERY_RADIUS_KM = 4.5
MIN_PER_KM = 3.0          # corridor travel time
TRANSFER_PENALTY_MIN = 2.0


def _dist(p: tuple[float, float], q: tuple[float, float]) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


def _base_graph() -> nx.Graph:
    G = nx.Graph()
    for name, (x, y, pop, income) in HUBS.items():
        r = _dist((x, y), (0.0, 0.0))
        G.add_node(
            name,
            pos=(x, y),
            population_weight=pop,
            income=income,
            a_v=A_BY_INCOME[income],
            dist_to_centre_km=round(r, 2),
            peripheral=r > PERIPHERY_RADIUS_KM,
        )
    return G


def _add_corridor(G: nx.Graph, u: str, v: str) -> None:
    d = _dist(G.nodes[u]["pos"], G.nodes[v]["pos"])
    G.add_edge(u, v, distance_km=round(d, 2), weight=round(d * MIN_PER_KM + TRANSFER_PENALTY_MIN, 2))


def _radial(G: nx.Graph) -> None:
    """Each hub connects to its nearest hub strictly closer to the centre -> tree rooted at Trindade."""
    for v in G.nodes:
        if v == CENTRE:
            continue
        rv = G.nodes[v]["dist_to_centre_km"]
        closer = [u for u in G.nodes if G.nodes[u]["dist_to_centre_km"] < rv]
        u = min(closer, key=lambda u: _dist(G.nodes[u]["pos"], G.nodes[v]["pos"]))
        # avoid tiny feeder chains: peripheral hubs feed into a non-peripheral hub
        if G.nodes[v]["peripheral"] and G.nodes[u]["peripheral"]:
            core = [w for w in closer if not G.nodes[w]["peripheral"]]
            u = min(core, key=lambda w: _dist(G.nodes[w]["pos"], G.nodes[v]["pos"]))
        _add_corridor(G, u, v)


def _small_world(G: nx.Graph, k: int, p: float, rng: random.Random) -> None:
    nodes = list(G.nodes)
    for v in nodes:
        nearest = sorted((u for u in nodes if u != v), key=lambda u: _dist(G.nodes[u]["pos"], G.nodes[v]["pos"]))
        for u in nearest[:k]:
            _add_corridor(G, u, v)
        if rng.random() < p:
            far = [u for u in nearest[k:] if not G.has_edge(u, v)]
            if far:
                _add_corridor(G, v, rng.choice(far))
    # guarantee connectivity
    comps = list(nx.connected_components(G))
    while len(comps) > 1:
        a, b = comps[0], comps[1]
        u, v = min(((x, y) for x in a for y in b), key=lambda e: _dist(G.nodes[e[0]]["pos"], G.nodes[e[1]]["pos"]))
        _add_corridor(G, u, v)
        comps = list(nx.connected_components(G))


def annotate_centrality(G: nx.Graph) -> None:
    """Store weighted betweenness, closeness and degree centrality as node attributes."""
    btw = nx.betweenness_centrality(G, weight="weight", normalized=True)
    clo = nx.closeness_centrality(G, distance="weight")
    deg = nx.degree_centrality(G)
    for v in G.nodes:
        G.nodes[v]["betweenness"] = round(btw[v], 4)
        G.nodes[v]["closeness"] = round(clo[v], 4)
        G.nodes[v]["degree_centrality"] = round(deg[v], 4)


def build_transit_graph(cfg: SimConfig | None = None, topology: str | None = None, seed: int | None = None) -> nx.Graph:
    """Build the transit graph for the given topology with centralities annotated."""
    cfg = cfg or SimConfig()
    topology = topology or cfg.topology
    seed = cfg.seed if seed is None else seed
    G = _base_graph()
    if topology == "radial":
        _radial(G)
    elif topology == "small_world":
        _small_world(G, cfg.small_world_k, cfg.small_world_p, random.Random(seed))
    else:
        raise ValueError(f"Unknown topology: {topology!r}")
    G.graph["topology"] = topology
    annotate_centrality(G)
    return G


def neighbour_access_weights(G: nx.Graph, share: float) -> dict[str, dict[str, float]]:
    """Fraction of the fleet at hub u that commuters at hub v can reach.

    Own hub = 1.0; adjacent hubs = share * exp(-(travel_time - 5) / 15), decaying with corridor travel time.
    """
    access: dict[str, dict[str, float]] = {}
    for v in G.nodes:
        access[v] = {v: 1.0}
        for u in G.neighbors(v):
            t = G.edges[u, v]["weight"]
            access[v][u] = round(share * math.exp(-max(0.0, t - 5.0) / 15.0), 4)
    return access
