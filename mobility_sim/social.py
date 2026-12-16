"""Layer 2 — Commuter social contagion network.

Friendship ties are spatially homophilous and coupled to the transit layer:
a commuter's friends mostly live at the same hub, some at hubs *adjacent in the
transit graph*, and a few anywhere. Hence the transit topology also shapes how
word-of-mouth spreads (multiplex coupling).
"""
from __future__ import annotations

import random

import networkx as nx


def build_social_network(
    home_hub: dict[int, str],
    transit: nx.Graph,
    mean_degree: int,
    p_same: float,
    p_adjacent: float,
    rng: random.Random,
    p_triadic: float = 0.0,
) -> nx.Graph:
    """Return an undirected friendship graph over commuter ids.

    Each commuter creates ``mean_degree // 2`` ties (so the mean degree is ~mean_degree).
    A fraction ``p_triadic`` of those ties is formed by triadic closure (friend of a friend),
    which produces the clustering typical of real friendship networks.
    """
    by_hub: dict[str, list[int]] = {}
    for cid, hub in home_hub.items():
        by_hub.setdefault(hub, []).append(cid)
    all_ids = list(home_hub)

    S = nx.Graph()
    S.add_nodes_from((cid, {"hub": hub}) for cid, hub in home_hub.items())
    ties = max(1, mean_degree // 2)
    for cid, hub in home_hub.items():
        neighbours = [h for h in transit.neighbors(hub) if by_hub.get(h)]
        for _ in range(ties):
            if rng.random() < p_triadic and S.degree(cid) > 0:
                f = rng.choice(list(S.neighbors(cid)))
                fof = [x for x in S.neighbors(f) if x != cid and not S.has_edge(cid, x)]
                if fof:
                    S.add_edge(cid, rng.choice(fof))
                    continue
            r = rng.random()
            if r < p_same and len(by_hub[hub]) > 1:
                pool = by_hub[hub]
            elif r < p_same + p_adjacent and neighbours:
                pool = by_hub[rng.choice(neighbours)]
            else:
                pool = all_ids
            for _attempt in range(5):
                other = rng.choice(pool)
                if other != cid and not S.has_edge(cid, other):
                    S.add_edge(cid, other)
                    break
    return S
