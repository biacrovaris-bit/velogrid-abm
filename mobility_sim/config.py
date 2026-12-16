"""Simulation configuration.

All tunable parameters live here so experiments (topology sweeps, multi-run
validation, shocks) only change a config object, never the model code.
Defaults are calibrated to the class baseline (Project Aura):
    P(Q) = a - b*Q, a = 140, c1 = 35 (VeloGrid), c2 = 45 (MetroMove),
    municipal fleet cap 1,400 vehicles, 15% low-income discount above 750 vehicles.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Topology = Literal["radial", "small_world"]


class OperatorConfig(BaseModel):
    name: str
    marginal_cost: float = Field(..., description="EUR per vehicle-month")
    initial_fleet: int = Field(0, description="Vehicles deployed at tick 0")
    initial_price: float = Field(70.0, description="Monthly pass price at tick 0 (EUR)")
    initial_share: float = Field(0.0, description="Share of willing commuters subscribed at tick 0")


class SimConfig(BaseModel):
    # --- general ---
    seed: int = 42
    n_ticks: int = Field(12, ge=1, description="Simulation length (1 tick = 1 month)")
    topology: Topology = "radial"

    # --- transit layer ---
    small_world_k: int = Field(3, description="Nearest geometric neighbours per hub (small-world)")
    small_world_p: float = Field(0.15, description="Probability of a long-range shortcut per hub")
    neighbour_access: float = Field(
        0.3, description="Share of an adjacent hub's fleet reachable by commuters (decays with distance)"
    )

    # --- commuters / social layer ---
    n_commuters: int = Field(2000, description="Number of commuter agents")
    agent_scale: float = Field(4.0, description="Real commuters represented by one agent")
    friends_per_commuter: int = Field(8, description="Mean degree of the social network")
    p_friend_same_hub: float = 0.6
    p_friend_adjacent_hub: float = 0.3  # remainder -> random hub
    p_triadic_closure: float = Field(0.4, description="Share of ties formed as friend-of-a-friend")
    wom_threshold_range: tuple[float, float] = Field(
        (0.25, 0.6), description="Granovetter threshold: share of friends on another option that triggers review"
    )
    wait_tolerance_range: tuple[float, float] = Field((5.0, 12.0), description="Minutes before dissatisfaction")
    random_review_prob: float = Field(0.05, description="Spontaneous review probability per tick")
    wait_cost_per_min: float = Field(3.0, description="EUR/month disutility per minute of average wait")
    social_weight: float = Field(15.0, description="EUR/month utility for full peer adoption of an option")
    loyalty_bonus: float = Field(5.0, description="EUR/month switching cost / inertia")

    # --- service model ---
    riders_per_vehicle: float = Field(3.0, description="Subscribers one vehicle serves without congestion")
    base_wait_min: float = Field(3.0, description="Wait time at load <= 1")
    surge_pricing: bool = True
    surge_sensitivity: float = Field(0.5, description="Price multiplier slope per unit load above 1")
    surge_cap: float = Field(1.5, description="Maximum surge multiplier")
    surge_dissatisfaction: float = Field(1.05, description="Surge multiplier above which subscribers are dissatisfied")

    # --- regulation (class baseline, City Ordinance 2026-14) ---
    fleet_cap: int = 1400
    discount_threshold: int = 750
    low_income_discount: float = 0.15

    operators: list[OperatorConfig] = Field(
        default_factory=lambda: [
            OperatorConfig(name="VeloGrid", marginal_cost=35.0, initial_fleet=0, initial_price=65.0),
            OperatorConfig(
                name="MetroMove", marginal_cost=45.0, initial_fleet=550, initial_price=75.0, initial_share=0.6
            ),
        ]
    )
