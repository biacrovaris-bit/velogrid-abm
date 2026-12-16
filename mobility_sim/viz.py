"""Static figures for the report and slides (matplotlib).

Palette (validated for colour-vision deficiency): VeloGrid = blue, MetroMove = orange,
radial = aqua, small-world = violet, no pass = grey. Every multi-series chart has a legend.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

if TYPE_CHECKING:  # pragma: no cover
    from .model import MobilityModel

OP_COLORS = {"VeloGrid": "#257de0", "MetroMove": "#f47230", "none": "#b5b5b5"}
TOPO_COLORS = {"radial": "#00b894", "small_world": "#6a4ce2"}
TOPO_LABELS = {"radial": "Radial (hub-and-spoke)", "small_world": "Small-world mesh"}
INK, INK2, GRID = "#222222", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def plot_transit_graph(G: nx.Graph, ax=None, title: str | None = None):
    ax = ax or plt.gca()
    pos = nx.get_node_attributes(G, "pos")
    btw = np.array([G.nodes[v]["betweenness"] for v in G.nodes])
    size = np.array([G.nodes[v]["population_weight"] for v in G.nodes]) * 420
    widths = [1.0 + 3.0 * (20 / G.edges[e]["weight"]) for e in G.edges]
    nx.draw_networkx_edges(G, pos, ax=ax, width=widths, edge_color="#bdbdbd")
    nodes = nx.draw_networkx_nodes(
        G, pos, ax=ax, node_size=size, node_color=btw, cmap="Blues", vmin=-0.15, vmax=max(0.75, btw.max()),
        edgecolors=[INK if G.nodes[v]["peripheral"] else "white" for v in G.nodes], linewidths=1.5,
    )
    for v, (x, y) in pos.items():
        label = v + (" *" if G.nodes[v]["income"] == "low" else "")
        above = v == "Bolhao"
        ax.annotate(label, (x, y), xytext=(0, 13 if above else -14), textcoords="offset points", ha="center",
                    va="bottom" if above else "top", fontsize=7.5, color=INK)
    ax.set_title(title or TOPO_LABELS.get(G.graph.get("topology"), ""), color=INK)
    ax.set_aspect("equal")
    ax.axis("off")
    return nodes


def fig_topologies(graphs: dict[str, nx.Graph], path: str) -> None:
    fig, axes = plt.subplots(1, len(graphs), figsize=(6.2 * len(graphs), 5.0))
    for ax, (t, G) in zip(np.atleast_1d(axes), graphs.items()):
        nodes = plot_transit_graph(G, ax)
    cb = fig.colorbar(nodes, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("Weighted betweenness centrality")
    fig.text(0.45, 0.06, "Node size = population · dark outline = peripheral hub (>4.5 km) · * = low-income hub · "
             "edge width = shorter travel time", ha="center", color=INK2, fontsize=8.5)
    fig.savefig(path)
    plt.close(fig)


def _band(ax, df: pd.DataFrame, col: str, color: str, label: str, ls: str = "-"):
    g = df.groupby("tick")[col]
    m, s = g.mean(), g.std().fillna(0)
    ax.plot(m.index, m.values, color=color, label=label, ls=ls)
    ax.fill_between(m.index, m - s, m + s, color=color, alpha=0.15, lw=0)


def fig_timeseries(model_runs: pd.DataFrame, equity: pd.DataFrame, path: str, title: str = "",
                   shock_tick: int | None = None) -> None:
    """model_runs: concatenated model_df of many runs (cols topology, seed, tick...)."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    panels = [
        ("VeloGrid_share", "VeloGrid subscriber share", None),
        ("profit", "Monthly profit (EUR)", None),
        ("consumer_surplus", "Consumer surplus (EUR/month)", None),
        ("peripheral_equity_ratio", "Peripheral Access Equity Ratio", 1.0),
    ]
    for ax, (col, ylabel, ref) in zip(axes.flat, panels):
        for t in model_runs.topology.unique():
            d = model_runs[model_runs.topology == t]
            if col == "profit":
                for op, ls in (("VeloGrid", "-"), ("MetroMove", "--")):
                    _band(ax, d, f"{op}_profit", TOPO_COLORS[t], f"{op} · {TOPO_LABELS[t]}", ls)
            elif col == "peripheral_equity_ratio":
                _band(ax, equity[equity.topology == t], col, TOPO_COLORS[t], TOPO_LABELS[t])
            else:
                _band(ax, d, col, TOPO_COLORS[t], TOPO_LABELS[t])
        if ref is not None:
            ax.axhline(ref, color=INK2, lw=1, ls=":")
            ax.annotate("parity", (model_runs.tick.max(), ref), xytext=(-4, 4), textcoords="offset points",
                        ha="right", fontsize=8, color=INK2)
        if shock_tick:
            ax.axvline(shock_tick, color=INK2, lw=1, ls="-.")
        ax.set_ylabel(ylabel)
    for ax in axes[1]:
        ax.set_xlabel("Tick (month)")
    axes[0, 1].legend(fontsize=7.5, loc="best")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle(title + "  (mean ± 1 SD across seeds)", color=INK)
    fig.savefig(path)
    plt.close(fig)


def fig_topology_bars(summary: pd.DataFrame, path: str, title: str = "") -> None:
    kpis = [
        ("VeloGrid_profit", "VeloGrid profit (EUR)"), ("MetroMove_profit", "MetroMove profit (EUR)"),
        ("consumer_surplus", "Consumer surplus (EUR)"), ("peripheral_equity_ratio", "Peripheral equity ratio"),
        ("mean_hub_hhi", "Mean hub HHI"), ("served_share", "Population served"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    topos = list(summary.topology.unique())
    for ax, (col, label) in zip(axes.flat, kpis):
        g = summary.groupby("topology")[col]
        m, s = g.mean().reindex(topos), g.std().reindex(topos).fillna(0)
        bars = ax.bar(range(len(topos)), m.values, yerr=s.values, color=[TOPO_COLORS[t] for t in topos],
                      width=0.6, capsize=4, error_kw={"ecolor": INK2, "lw": 1})
        ax.set_xticks(range(len(topos)), [TOPO_LABELS[t].split(" (")[0] for t in topos])
        ax.set_title(label, fontsize=10, color=INK)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, (m + s).max() * 1.18)
        for b, v, e in zip(bars, m.values, s.values):
            ax.annotate(f"{v:,.2f}" if abs(v) < 10 else f"{v:,.0f}", (b.get_x() + b.get_width() / 2, v + e),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
    fig.suptitle(title + f"  (last 3 ticks, mean ± SD, n={summary.seed.nunique()} seeds)", color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_switching(model_runs: pd.DataFrame, path: str, title: str = "") -> None:
    causes = [("switches_experience", "Bad experience (wait / surge)", "#ec4647"),
              ("switches_word_of_mouth", "Word-of-mouth", "#257de0"),
              ("switches_random", "Spontaneous", "#b5b5b5")]
    topos = list(model_runs.topology.unique())
    fig, axes = plt.subplots(1, len(topos), figsize=(5.5 * len(topos), 3.8), sharey=True)
    for ax, t in zip(np.atleast_1d(axes), topos):
        d = model_runs[(model_runs.topology == t) & (model_runs.tick > 0)].groupby("tick")[[c for c, *_ in causes]].mean()
        bottom = np.zeros(len(d))
        for col, label, color in causes:
            ax.bar(d.index, d[col], bottom=bottom, color=color, label=label, width=0.8, edgecolor="white", lw=1)
            bottom += d[col].to_numpy()
        ax.set_title(TOPO_LABELS[t], color=INK)
        ax.set_xlabel("Tick (month)")
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("Commuter agents switching (mean)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle(title, color=INK, y=1.04)
    fig.savefig(path)
    plt.close(fig)


def fig_social_network(model: "MobilityModel", path: str, hubs: list[str] | None = None) -> None:
    hubs = hubs or ["Campanha", "Rio Tinto", "Gondomar"]
    S = model.social
    keep = [c.unique_id for c in model.commuters if c.hub in hubs]
    sub = S.subgraph(keep)
    sub = sub.subgraph(max(nx.connected_components(sub), key=len))
    choice = {c.unique_id: c.choice for c in model.commuters}
    pos = nx.spring_layout(sub, seed=1, iterations=80)
    fig, ax = plt.subplots(figsize=(8, 7))
    nx.draw_networkx_edges(sub, pos, ax=ax, edge_color="#d0d0d0", width=0.5)
    for op, col in OP_COLORS.items():
        nl = [n for n in sub if choice[n] == op]
        nx.draw_networkx_nodes(sub, pos, nodelist=nl, node_color=col, node_size=22, ax=ax,
                               edgecolors="white", linewidths=0.5, label=op if op != "none" else "No pass")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(f"Commuter friendship network — {', '.join(hubs)} (tick {model.tick})", color=INK)
    ax.axis("off")
    fig.savefig(path)
    plt.close(fig)


def fig_social_structure(model: "MobilityModel", cascades: pd.DataFrame, path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    degs = [d for _, d in model.social.degree()]
    axes[0].hist(degs, bins=range(min(degs), max(degs) + 2), color=OP_COLORS["VeloGrid"], edgecolor="white")
    axes[0].set_xlabel("Number of friends (degree)")
    axes[0].set_ylabel("Commuters")
    axes[0].set_title("Social network degree distribution", color=INK)
    if len(cascades):
        vc = cascades["size"].value_counts().sort_index()
        axes[1].bar(vc.index, vc.values, color=OP_COLORS["MetroMove"], edgecolor="white")
        axes[1].set_yscale("log")
    axes[1].set_xlabel("Cascade size (connected friends switching together)")
    axes[1].set_ylabel("Count (log scale)")
    axes[1].set_title("Switching cascade sizes", color=INK)
    for ax in axes:
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_hub_access(hub_last: pd.DataFrame, path: str) -> None:
    """Accessible vehicles per 1,000 residents vs betweenness, per hub, by topology."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for t in hub_last.topology.unique():
        d = hub_last[hub_last.topology == t]
        ax.scatter(d.betweenness, d.access_per_1000, s=60, color=TOPO_COLORS[t], label=TOPO_LABELS[t],
                   edgecolors="white", linewidths=1.5, marker="o")
        per = d[d.peripheral]
        ax.scatter(per.betweenness, per.access_per_1000, s=150, facecolors="none", edgecolors=TOPO_COLORS[t], lw=1)
    ax.set_xlabel("Hub betweenness centrality")
    ax.set_ylabel("Accessible vehicles per 1,000 residents")
    ax.set_title("Service access by hub (ring = peripheral hub)", color=INK)
    ax.legend()
    fig.savefig(path)
    plt.close(fig)
