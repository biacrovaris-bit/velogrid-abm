"""Typed contract between the simulation (Layer: environment) and operator agents.

Every tick the model hands each operator a ``MarketObservation`` and expects an
``OperatorDecision`` back. Rule-based policies (policies.py) and LLM agents
(CrewAI / LangGraph, built by the agentic-layer teammate) both use exactly these
schemas, so they are interchangeable.

Units
-----
* ``population``, ``*_subscribers``, ``unsubscribed_willing``: real commuters
  (agent counts already multiplied by ``agent_scale``).
* fleet: vehicles. price: EUR per monthly pass. wait: minutes.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class NodeObservation(BaseModel):
    hub: str
    population: float = Field(..., description="Commuters living at this hub")
    a_v: float = Field(..., description="Max willingness-to-pay index at this hub (EUR/month)")
    income: str
    peripheral: bool
    low_income_discount_applies: bool = Field(..., description="True if hub is low-income (discount rule target)")
    betweenness: float
    my_fleet: int
    my_price: float
    my_effective_price: float = Field(..., description="Price actually paid incl. surge and mandated discount")
    my_subscribers: float
    my_wait_min: float | None
    my_load: float | None = Field(None, description="Subscribers per vehicle capacity in this hub's catchment")
    rival_fleet: int
    rival_price: float
    rival_subscribers: float
    rival_wait_min: float | None
    unsubscribed_willing: float = Field(
        ..., description="Commuters at this hub with WTP above the cheapest current price who use neither operator"
    )
    hhi: float = Field(..., description="Herfindahl-Hirschman index of subscriber shares at this hub (0-10000)")


class MarketObservation(BaseModel):
    tick: int
    operator: str
    rival: str
    marginal_cost: float
    riders_per_vehicle: float
    fleet_cap: int
    discount_threshold: int
    low_income_discount: float
    my_total_fleet: int
    rival_total_fleet: int
    my_profit_last_tick: float
    rival_profit_last_tick: float
    my_market_share: float
    nodes: list[NodeObservation]
    events: list[str] = Field(default_factory=list, description="Exogenous shocks / regulator notices this tick")

    def to_prompt_table(self) -> str:
        """Compact text table for LLM prompts (keeps context small)."""
        head = (
            f"Tick {self.tick} | {self.operator} vs {self.rival} | c={self.marginal_cost} | "
            f"my fleet={self.my_total_fleet}, rival fleet={self.rival_total_fleet}, cap={self.fleet_cap} | "
            f"last profit={self.my_profit_last_tick:.0f} (rival {self.rival_profit_last_tick:.0f}) | "
            f"share={self.my_market_share:.2%}\n"
        )
        cols = "hub|periph|a_v|btw|my_fleet|my_price|my_subs|my_wait|rival_fleet|rival_price|rival_subs|rival_wait|unserved|HHI"
        rows = [
            f"{n.hub}|{'Y' if n.peripheral else 'N'}|{n.a_v:.0f}|{n.betweenness:.2f}|{n.my_fleet}|{n.my_price:.1f}|"
            f"{n.my_subscribers:.0f}|{_fmt(n.my_wait_min)}|{n.rival_fleet}|{n.rival_price:.1f}|"
            f"{n.rival_subscribers:.0f}|{_fmt(n.rival_wait_min)}|{n.unsubscribed_willing:.0f}|{n.hhi:.0f}"
            for n in self.nodes
        ]
        ev = ("\nEvents: " + "; ".join(self.events)) if self.events else ""
        return head + cols + "\n" + "\n".join(rows) + ev


def _fmt(x: float | None) -> str:
    return "-" if x is None else f"{x:.1f}"


class NodeAllocation(BaseModel):
    hub: str
    fleet: int = Field(..., ge=0, le=2000, description="Vehicles to deploy at this hub")
    price: float = Field(..., ge=5.0, le=300.0, description="Monthly pass price at this hub (EUR)")


class OperatorDecision(BaseModel):
    allocations: list[NodeAllocation]
    rationale: str = ""

    @field_validator("allocations")
    @classmethod
    def unique_hubs(cls, v: list[NodeAllocation]) -> list[NodeAllocation]:
        hubs = [a.hub for a in v]
        if len(hubs) != len(set(hubs)):
            raise ValueError("Each hub may appear only once in allocations")
        return v

    @property
    def total_fleet(self) -> int:
        return sum(a.fleet for a in self.allocations)
