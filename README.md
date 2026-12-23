# VeloGrid vs MetroMove — multi-layer agent-based model with LLM agents

Agentic AI Project 2: Agent-Based Model + Large Language Model agents + Social Networks.
The repository contains the **simulation layer** (Mesa + NetworkX), the **agentic layer** (an LLM operator
with memory, reflection, planning and tools), the **governance layer** (a Managing Partner with SDG
guardrails and a Municipal Transit Regulator) and the **validation protocol** (topology sweep and
multi-run agentic consistency).

The simulation layer extends the class *Project Aura* duopoly (VeloGrid Mobility vs MetroMove) into a spatial, multi-period, multi-layer model:

* **Layer 1: urban transit graph** *G = (V, E)* with 12 Porto-North hubs. Each hub has its own population, income level, willingness-to-pay index *a_v* and weighted betweenness. Hubs are linked by corridors weighted by travel time.
* **Layer 2: commuter social contagion network**, 2,000 commuter agents. A commuter changes pass because of a bad experience (wait or surge), word-of-mouth from friends (Granovetter threshold) or a spontaneous review.
* **Operators** (VeloGrid, MetroMove) choose a fleet and a price per hub every tick, over T ≥ 10 ticks. They do it through a typed interface (`MarketObservation` → `OperatorDecision`), so a rule-based policy and an LLM agent are interchangeable.
* **Regulation from the class baseline**: a combined fleet cap of 1,400 vehicles, and a 15 % low-income discount for any operator above 750 vehicles.
* **Agentic layer**: VeloGrid can be run by an LLM agent following the loop Observe → Recall → Plan → Act → Reflect → Update, with two what-if simulation tools and a separate critic (see [Agentic layer](#agentic-layer-llm-operator)).
* **Governance layer**: a Managing Partner enforces two SDG guardrails (peripheral equity and service level) and writes an Executive Brief with the SDG audit; a deterministic Municipal Transit Regulator audits concentration, predatory pricing, coverage and service quality.

## Quick start

```bash
uv sync            # installs Python 3.12 + dependencies (Python 3.11-3.13 supported)
uv run pytest      # 50 tests, all offline (fake LLMs, no API calls)
uv run python scripts/run_topology_sweep.py --seeds 5     # rule-based sweep, ~15-30 s, writes results/
uv run python examples/llm_policy_template.py             # minimal LLM integration demo (offline fake LLM)

# LLM agent (needs a .env file, see "LLM setup")
uv run python scripts/check_llm.py                        # connection + 2-tick smoke test
uv run python scripts/run_llm_episode.py                  # one 12-tick run, LLM VeloGrid vs rules
uv run python scripts/run_llm_experiments.py              # 2 topologies x 3 runs + full analysis
uv run python scripts/run_regulator_audit.py results/llm_experiments   # regulator audit of saved runs
```

Every LLM script also accepts `--fake` (offline fake LLM) to test the pipeline without using API quota.

```python
from mobility_sim import MobilityModel, SimConfig
m = MobilityModel(SimConfig(topology="small_world", seed=1, n_ticks=12)).run()
m.model_df()      # one row per tick: profits, shares, consumer surplus, switches, herding...
m.hub_df()        # one row per hub per tick: fleets, prices, subscribers, waits, loads
m.switches_df()   # every switch event with its cause
m.decisions_df()  # every operator decision (valid / invalid, rationale)
```

## Repository layout

| File | Contents |
|---|---|
| `mobility_sim/config.py` | `SimConfig`: every parameter, calibrated to the class baseline (a = 140, c1 = 35, c2 = 45, cap 1400, threshold 750) |
| `mobility_sim/network.py` | Hubs, the two topologies, weighted centralities, corridor access matrix |
| `mobility_sim/social.py` | Commuter friendship network (spatial homophily + triadic closure, coupled to the transit graph) |
| `mobility_sim/agents.py` | `CommuterAgent` (review → choose → experience) and `OperatorAgent` (Mesa agents) |
| `mobility_sim/model.py` | `MobilityModel`: tick loop, market clearing, cap and discount rules, data recording, shocks |
| `mobility_sim/schemas.py` | **Pydantic contract** between the simulation and the operator agents |
| `mobility_sim/policies.py` | `OperatorPolicy` protocol plus the `StaticPolicy` and `HeuristicPolicy` baselines |
| `mobility_sim/metrics.py` | SNA metrics (transit and social), HHI, coverage, Peripheral Access Equity Ratio, cascades |
| `mobility_sim/experiments.py` | Scenarios (baseline / subsidy-and-cap shock) and multi-seed topology `sweep()` |
| `mobility_sim/viz.py` | Report figures |
| `scripts/run_topology_sweep.py` | Full topology sensitivity experiment → `results/tables`, `results/figures` |
| `examples/llm_policy_template.py` | Skeleton of an LLM operator implementing Observe → Recall → Plan → Act → Reflect → Update |
| `mobility_sim/llm_backend.py` | LLM connection from `.env` (OpenAI-compatible: Gemini, Ollama, OpenAI), JSON extraction, function-calling client, shared rate limiter |
| `mobility_sim/llm_agent.py` | `LLMOperatorAgent`: the agentic loop, episodic + long-term memory, LLM critic, tool loop, retries and fallback, logs |
| `mobility_sim/tools.py` | Deterministic what-if tools `compare_options` and `evaluate_plan` (simulate a copy of the model) |
| `mobility_sim/governance.py` | `ManagingPartner` (equity + service-level guardrails) and the `ExecutiveBrief` Pydantic schema (SDG audit) |
| `mobility_sim/regulator.py` | Municipal Transit Regulator: deterministic audit rules, scorecard, optional online notices |
| `scripts/check_llm.py` | Step-by-step connection test of the LLM in `.env` |
| `scripts/llm_speed_test.py`, `scripts/find_fast_model.py`, `scripts/check_tools.py` | Diagnostics: latency, fastest available model, function-calling round trip |
| `scripts/run_llm_episode.py` | One simulation with the LLM agent; saves logs, briefs, regulator findings and the rule-based comparison |
| `scripts/run_llm_experiments.py` | Multi-run agentic consistency × topology sweep (resumable) + analysis tables and figures |
| `scripts/run_regulator_audit.py` | Regulator audit of any saved run or of the rule-based sweep |
| `.env.example` | Template for the LLM settings (copy to `.env`, never commit `.env`) |
| `tests/` | pytest suite (simulation, LLM backend, agent, tools, governance, regulator) |

## Model

### Transit layer

Both topologies use the **same 12 hubs**. Only the corridors change, which keeps the comparison fair.

| | Radial (hub-and-spoke) | Small-world mesh |
|---|---|---|
| Construction | each hub links to the nearest hub closer to Trindade (a tree) | each hub links to its 3 nearest hubs, plus a long-range shortcut with p = 0.15 |
| Corridors / density | 11 / 0.17 | 26 / 0.39 |
| Clustering | 0.00 | 0.39 |
| Average path (hops / minutes) | 2.95 / 29.6 | 1.68 / 22.6 |
| Betweenness centralization | 0.58 | 0.19 |

*a_v* is 160 at high-income hubs, 140 at mid-income hubs and 110 at low-income hubs. A hub is **peripheral** if it lies more than 4.5 km from the centre.

### Demand and service

* Each commuter's WTP is drawn from U(0, a_v). This gives a linear inverse demand at each hub, P_v(Q) = a_v (1 − Q/N_v), which is consistent with the class Cournot model. One agent represents 4 commuters.
* A subscriber at hub *v* also uses vehicles at adjacent hubs. Access to a neighbour's fleet is 0.3 × exp(−(t − 5)/15), where *t* is the corridor travel time. This **gravity flow over the transit graph** is what makes topology matter for service.
* Load = demand pressure / (fleet × 3 riders per vehicle). Wait = 3 min × max(1, load)². Surge = 1 + 0.5 × (load − 1), capped at 1.5.
* Utility of an operator = WTP − effective price − 3 €/min × wait + 15 € × (share of friends on that operator) + 5 € loyalty bonus. The outside option ("no pass") has utility 0.

### Tick loop (1 tick = 1 month)

1. Events and shocks fire.
2. Operators observe and decide.
3. The cap is enforced pro-rata, and the discount rule is applied.
4. Expected service is computed.
5. Commuters review and choose, simultaneously, based on a snapshot of their friends' choices.
6. The market clears.
7. Commuters record their experience. Dissatisfaction feeds the next tick.
8. Data is recorded.

Invalid or crashing operator decisions are logged in `decisions_df()` and the operator keeps its previous allocation. This feeds directly into the tool-call and schema-compliance metrics.

## Interfaces for the rest of the team

### Agentic layer (LLM operators)

Implement any class with `decide(obs: MarketObservation) -> OperatorDecision`, then pass it in:

```python
MobilityModel(cfg, policies={"VeloGrid": MyLLMAgent(...)})
# or, in sweeps:
sweep(scenario="shock", policy_factory=lambda: {"VeloGrid": MyLLMAgent(...)})
```

* `obs.to_prompt_table()` renders a compact per-hub table for prompts.
* `obs.events` carries shock and regulator messages.
* See `examples/llm_policy_template.py` for the memory, reflection and fallback pattern.
* MetroMove stays on `HeuristicPolicy` unless you replace it too.

### Governance / SDG / validation

Now implemented: see [Governance layer](#governance-layer-managing-partner-sdg-guardrails-and-regulator) below.

* `metrics.peripheral_access_equity_ratio(hub_df, ops)` is the SDG indicator. It is the number of accessible vehicles per 1,000 residents in peripheral hubs divided by the same number in central hubs, where 1 = parity.
* `metrics.hhi_by_hub` gives the HHI per hub and `metrics.coverage` the share of residents with ≥ 200 accessible vehicles per 1,000.
* A regulator agent or guardrail can read the same `MarketObservation` (each node carries `hhi`, `peripheral` and `betweenness`) and inject notices with `model.add_shock(tick, message, effect)`.
* For multi-run consistency, `run_summary()` includes `*_invalid_decisions` and `decisions_df()` keeps every rationale.

### Experiments and report

* `results/tables/*.csv` (time series, hub series, equity, cascades, summaries).
* `results/figures/01–07*.png`.


## LLM setup

1. Copy `.env.example` to `.env` and keep one block uncommented. The project was developed with the
   **Google Gemini free tier** through its OpenAI-compatible endpoint:

   ```
   LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
   LLM_API_KEY=<your key from aistudio.google.com>
   LLM_MODEL=gemini-3.5-flash-lite
   LLM_RPM=14
   ```

   Local Ollama (`LLM_BASE_URL=http://localhost:11434/v1`) and OpenAI also work. `.env` is git-ignored.
2. `uv run python scripts/check_llm.py` must print `OK, connected.` and `2/2` valid decisions.

Practical notes, all handled by the code and documented for the AI-usage reflection:

* **Model choice.** `scripts/find_fast_model.py` ranks the models available to your key. `gemini-3.8-flash`
  was overloaded (HTTP 503, 30-80 s per call); `gemini-3.5-flash-lite` answers in about 1 s. Use a fixed
  model name, not a `*-latest` alias, so repeated runs use the same model.
* **Rate limits.** The free tier allows about 15 requests per minute per model and a daily quota. All LLM
  clients share one sliding-window limiter (`LLM_RPM`). HTTP 429/503 errors are retried with the waiting
  time suggested by the API; request errors (400) are not retried. A full 12-tick run makes about 40-50
  calls (3-4 min); the 6-run experiment needs about 300 calls, roughly one day of free quota.
* **Gemini 3 function calling** requires the hidden `thought_signature` returned with each tool call to be
  sent back unchanged. The agent therefore re-sends the raw assistant message (`extra_content` field).
* **CrewAI is not used in the experiments.** The agent calls the OpenAI-compatible API directly, to control retries,
  the rate limit and Gemini's function calling. `get_crew_llm()` is kept only for compatibility with the class
  CrewAI examples; its telemetry is disabled in `llm_backend.py`.

## Agentic layer (LLM operator)

`LLMOperatorAgent` (`mobility_sim/llm_agent.py`) implements the `OperatorPolicy` interface, so it replaces the
rule-based VeloGrid without any change to the simulation. MetroMove stays on `HeuristicPolicy`.

Each tick runs the agentic loop:

| Step | Implementation |
|---|---|
| **Observe** | `MarketObservation.to_prompt_table()`: one row per hub (demand, centrality, own and rival fleet, price, riders, wait, HHI) plus events |
| **Recall** | Episodic memory of the last 5 ticks (plan, decision, outcome, lesson) and up to 3 long-term **strategy notes** |
| **Plan** | The LLM writes a short plan and explores options with the tools before deciding (native function calling) |
| **Act** | Fleet and price for every hub, validated against the `LLMResponse` / `OperatorDecision` Pydantic schemas |
| **Reflect** | Next tick, a separate **critic** call judges the previous plan using facts computed in Python (profit and share change, own vs rival price, congested and idle hubs, riders won and lost) |
| **Update** | The lesson goes to episodic memory; the critic rewrites the strategy notes (long-term memory). Managing Partner overrides are also stored |

**Tools** (`mobility_sim/tools.py`). The LLM never computes market outcomes itself. Both tools deep-copy the
model, apply a plan, assume the rival keeps its current plan and simulate 6 months ahead with fresh random
numbers (a forecast, not a peek at the real future); the real model is never modified.

* `compare_options`: a grid of fleet multipliers (×0.8, 1, 1.25, 1.5) × price changes (−10 %, 0, +10 %), ranked
  by average monthly profit, with share, equity ratio, rule warnings and the full allocation of the top 3.
* `evaluate_plan`: projection of one specific plan written by the LLM, compared with keeping last month's plan.

**Robustness**: JSON is extracted from Markdown fences; forgotten hubs keep their current settings; an invalid
answer gets one retry with the validation error fed back; a tool bypass gets one reminder; if everything fails
the rule-based policy decides that tick (`FALLBACK`). Nothing can crash a run.

**Logged for validation** (`agent_log.csv`, `reflection_log.csv`): status (first try / after retry / repaired /
fallback), attempts, latency, tool calls, invalid tool calls, tool bypass, whether the final plan was one the
tool evaluated, the projected vs real profit, plan, rationale and raw reply.

Design history (useful for the report): the agent was built in stages and each stage was run on the same seed.
Without reflection the LLM anchored on the 750-vehicle rule and priced uniformly; a rule-based reflection did not
notice market-share losses; the LLM critic fixed that but caused over-correction (oscillating fleets); tools with
a 2-month horizon made the agent myopic and it hardly explored prices; `compare_options` with a 6-month horizon
made it beat the rule-based operator on profit, but exposed surge exploitation (see results).

## Governance layer: Managing Partner, SDG guardrails and regulator

**SDGs.** Primary: **SDG 11** Sustainable Cities and Communities (target 11.2, accessible transport for all).
Secondary: **SDG 10** Reduced Inequalities (peripheral hubs are mostly low-income).
**SDG metric in Python:** `metrics.peripheral_access_equity_ratio` (accessible vehicles per resident in peripheral
hubs / in central hubs; 1 = parity).

**Managing Partner** (`mobility_sim/governance.py`) sits between the LLM strategist and the market:

1. **Equity guardrail.** If the proposed plan would give an equity ratio below θ (default **0.70**), vehicles are
   moved from central to peripheral hubs in steps of 5 % of the fleet (then added in the periphery if needed,
   never crossing the 750-vehicle discount rule). θ = 0.70 is roughly the 10th percentile of the ratio under the
   rule-based operators on the radial network ("never worse than the status quo"); θ = 0.80 (four-fifths rule)
   is the demanding alternative.
2. **Service-level guardrail.** The plan is projected one month ahead; at any hub where the load would exceed
   1.5 (riders per vehicle capacity, about 6 min of waiting) vehicles are added. This guardrail was introduced
   after the first experiment: the equity ratio is relative, so a plan that starves the centre *and* the
   periphery passes it (Goodhart's law).
3. The correction is deterministic (auditable and testable); the LLM only writes the board justification.
4. The "price of equity" (projected 6-month profit before vs after the correction) is recorded.
5. The strategist is told about every override, which enters its memory.

Every tick produces an **`ExecutiveBrief`** (Pydantic) with the SDG audit fields: `sdg_primary`, `sdg_secondary`,
`sdg_metric`, `equity_threshold`, `equity_ratio_proposed/approved`, `guardrail_triggered`, `service_max_load`,
`max_hub_load_proposed/approved`, `service_guardrail_triggered`, vehicles moved/added, projected profits,
`price_of_equity` and `rationale` → `executive_briefs.csv` / `.jsonl`.

**Municipal Transit Regulator** (`mobility_sim/regulator.py`), deterministic, per tick, hub and operator:

| Rule | Test |
|---|---|
| Dominance | one operator holds ≥ 80 % of a hub's riders (in a duopoly the HHI is never below 5,000, so the usual 2,500 line is meaningless) |
| Predatory pricing | at high-centrality hubs (top betweenness quartile): revenue per vehicle below marginal cost while pricing ≥ 15 % below the rival (Areeda-Turner style; entry month excluded) |
| Peripheral coverage | peripheral hub with < 200 accessible vehicles per 1,000 residents; city-wide equity ratio below 0.70 |
| Service quality | operator load > 1.5 or wait > 10 min at a hub with riders |

Use it offline (`regulator.audit(hub_df, ...)`, `scripts/run_regulator_audit.py`) or online with
`run_llm_episode.py --regulator-notices`, which posts high-severity findings into the agents' next
`obs.events`. Experiments use the offline audit so that the experimental conditions are unchanged.

## Experiments with the LLM agent

`scripts/run_llm_experiments.py` implements the validation protocol of the assignment:

* **Multi-run agentic consistency (N ≥ 3)**: the full pipeline (strategist + tools + critic + Managing Partner)
  is run N = 3 times with **identical inputs** (same seed, topology and parameters); only the LLM's randomness differs.
* **Topology sweep**: the same protocol on the radial and the small-world network, each compared with the
  rule-based VeloGrid on the same seed.

```bash
uv run python scripts/run_llm_experiments.py --max-load 0   # scenario 1: equity guardrail only -> results/llm_experiments/
uv run python scripts/run_llm_experiments.py                # scenario 2: equity + service guardrails -> results/llm_experiments_service/
uv run python scripts/run_llm_experiments.py --analyze-only # rebuild tables and figures without API calls
```

Runs are resumable (finished runs have a `DONE` file and are skipped), so the command can simply be repeated
when the daily API quota runs out. A run where most decisions fell back to the rules is discarded automatically.

Outputs in `<experiment>/analysis/`:

| File | Content |
|---|---|
| `tables/agentic_metrics_per_run.csv`, `agentic_metrics_summary.csv` | schema-valid rate, first-try rate, fallbacks, critic validity, tool calls per tick, invalid tool calls, tool bypass, final plan evaluated by the tool, tool forecast error, guardrail fires, latency |
| `tables/decision_stability.csv` | tick-1 decision dispersion (the only tick with identical states): fleet CV, price SD, cosine similarity of allocations; trajectory dispersion; final-profit CV |
| `tables/outcomes_per_run.csv`, `outcomes_llm_summary.csv` | profits, shares, consumer surplus, welfare, coverage, equity, HHI, rider-weighted wait, worst hub load (LLM mean ± SD vs rules) |
| `tables/regulator_audit.csv` | regulator findings (ticks flagged per rule) for every LLM run and the rule-based benchmark |
| `tables/sna_switching.csv`, `figures/L4_switching_causes.png` | social layer per run: switches by cause (bad experience, word-of-mouth, spontaneous), worst single-month exodus, choice assortativity (herding), worst hub load; LLM runs vs rules |
| `figures/L1_trajectories_multirun.png` | fleet, profit and equity over time: each LLM run vs rules, with the SDG threshold |
| `figures/L2_topology_comparison.png` | radial vs small-world, LLM vs rules |
| `results/scenario_comparison/L3_guardrail_scenarios.png`, `guardrail_scenarios.csv` | rules vs "equity only" vs "equity + service" (built when both experiments exist) |

## LLM results: two guardrail scenarios (seed 0, N = 3 runs per topology)

Model `gemini-3.5-flash-lite`, 12 ticks, θ = 0.70. **Scenario 1**: equity guardrail only
(`results/llm_experiments/`). **Scenario 2**: equity + service-level guardrail, max load 1.5
(`results/llm_experiments_service/`). Comparison: `results/scenario_comparison/`.

**Agentic validation (both scenarios, 12 runs, 144 decisions).** 143/144 decisions schema-valid (141 at the first
attempt; one fallback after the agent used up its tool rounds), 0 invalid tool calls, 0 tool bypasses, 142/144
final plans evaluated by the tool beforehand, 131/132 valid critic reflections, 1.1-1.8 tool calls per tick.
Tick-1 allocations across hubs are almost identical between runs (cosine similarity 0.996-1.0); the chosen
total fleet varies more (CV 2-53 %), and trajectories diverge afterwards.

Mean of the last 3 ticks, LLM mean ± SD over 3 runs:

| | Radial: rules | Radial: equity only | Radial: equity + service | Small-world: rules | Small-world: equity only | Small-world: equity + service |
|---|---|---|---|---|---|---|
| VeloGrid profit (k€/month) | 75.8 | 101.0 ± 7.7 | 58.1 ± 7.1 | 72.0 | 88.2 ± 27.8 | 71.6 ± 7.9 |
| Consumer surplus (k€/month) | 109.1 | 3.6 ± 127.4 | 83.2 ± 14.9 | 120.2 | 125.2 ± 15.2 | 123.5 ± 10.7 |
| Total welfare (k€/month) | 228.4 | 160.3 ± 87.3 | 225.0 ± 8.7 | 230.4 | 239.0 ± 1.1 | 232.9 ± 5.6 |
| Rider-weighted wait (min) | 3.0 | 18.7 ± 19.7 | 3.7 ± 0.4 | 3.0 | 3.4 ± 0.1 | 3.2 ± 0.1 |
| Worst hub load | 0.97 | 3.31 ± 2.32 | 1.21 ± 0.14 | 1.00 | 1.18 ± 0.02 | 1.15 ± 0.09 |
| Coverage | 0.68 | 0.52 ± 0.38 | 0.51 ± 0.14 | 1.00 | 1.00 | 0.88 ± 0.13 |
| Peripheral equity ratio | 0.74 | 0.78 ± 0.05 | 0.75 ± 0.02 | 0.87 | 0.91 ± 0.04 | 0.82 ± 0.09 |

Findings:
* **Surge exploitation and herding (scenario 1).** In 3 of 6 runs the agent learned a boom-bust strategy: tiny
  fleets, a flood of riders attracted by last month's good service (word-of-mouth herding), loads of 4-23, waits
  of 26-60 min at the worst hub (the model caps waits at 60 min), surge prices, then a mass exodus. Its profit edge over the rule-based operator came largely from
  consumers: radial consumer surplus fell from 109 k€ to about zero on average, with a huge spread.
* **Goodhart's law.** The equity guardrail did not stop it: the ratio is relative, so it stays acceptable when the
  centre and the periphery are both starved (one radial run: coverage 18 %, equity 0.73).
* **The service-level guardrail removed the boom-bust cycles** in all 6 runs: radial waits went from 18.7 to
  3.7 min, the worst hub load from 3.3 to 1.2, consumer surplus from ≈ 0 to 83 k€, and total welfare rose by
  40 %, with much lower variance. The regulator's service-quality findings for VeloGrid fell from 2-3 ticks per
  exploiting run to almost none.
* **Price of the guardrails.** VeloGrid's profit drops (radial 101 → 58 k€, below the rule-based 76 k€; small-world
  88 → 72 k€, equal to the rules). Once it cannot exploit riders, the LLM agent no longer beats the simple
  rule-based operator on the radial network.
* **The strategist does not internalise the guardrails.** It keeps proposing lean fleets, the Managing Partner keeps
  adding vehicles (service guardrail fired in 4/12 ticks in every radial run, 300-530 vehicles per run), and the
  critic even writes lessons against the overrides ("do not override demand-driven deployments with arbitrary
  peripheral vehicle quotas"). Governance works as an external constraint, not as a learned value. A natural
  extension is constraint-aware planning: show the guardrails inside the what-if tools or as penalties.
* **Topology matters.** The small-world mesh is more robust in every scenario (higher consumer surplus and
  coverage, smaller guardrail costs). The radial network concentrates congestion on transfer hubs, which is where
  exploitation happened and where guardrails matter most.
* **Forecast accuracy.** The tool's one-month profit forecast is accurate in stable runs (MAE ≈ 1.3-1.8 k€) and
  poor in boom-bust runs or when the Managing Partner rewrites the plan after the forecast (MAE 11-24 k€).
* The guardrails act ex ante with the rival's current fleet; because the rival moves at the same time, the realised
  equity ratio occasionally dips just below 0.70 (e.g. 0.65-0.69 in single ticks).

## First results (rule-based operators, 5 seeds, mean of the last 3 ticks)

| | Radial baseline | Small-world baseline | Radial + shock | Small-world + shock |
|---|---|---|---|---|
| VeloGrid profit (€/month) | 74,046 ± 3,665 | 76,295 ± 2,632 | 81,055 ± 5,496 | 80,149 ± 2,024 |
| MetroMove profit (€/month) | 43,458 ± 5,694 | 37,645 ± 3,390 | 58,092 ± 4,224 | 53,851 ± 2,201 |
| Consumer surplus (€/month) | 116,059 ± 6,027 | 121,044 ± 3,347 | 111,674 ± 5,593 | 116,039 ± 3,462 |
| Peripheral Access Equity Ratio | **0.75** ± 0.02 | **0.86** ± 0.02 | 0.74 ± 0.02 | 0.85 ± 0.03 |
| Population coverage | 0.72 | 1.00 | 0.58 | 0.96 |
| Experience-driven switches | 28 ± 26 | 0 | 29 ± 26 | 0 |

Observations:
* The **sparse radial network concentrates congestion and betweenness** on a few transfer hubs (Bolhão, Asprela). Commuters there leave because of bad experiences, which never happens in the mesh. Peripheral low-income hubs end up with about 25 % less accessible fleet per resident.
* The **small-world mesh** spreads access through corridors, so consumers gain and the incumbent earns less.
* The shock (MetroMove cost 45 → 22, cap 1,400 → 1,150 from tick 6) makes the cap bind in 7 of 12 ticks and raises MetroMove's profit.
* The social network is clustered (≈ 0.17) and modular (Q ≈ 0.5, with communities matching hubs). Choice assortativity of ≈ 0.10 shows mild herding. Word-of-mouth explains about 35 % of all switches.

## Assumptions and limitations

* Access to a neighbouring hub's fleet is shared: a vehicle can be reached from several hubs. Load, however, is computed on actual demand pressure, so capacity is not double-counted.
* The heuristic operators ignore marginal cost when pricing, apart from a floor of 1.15 × c. This is why the subsidy shock changes MetroMove's prices only a little: it is a deliberate benchmark for the LLM agent.
* The cap is enforced pro-rata on both operators. An alternative allocation rule could be added by the regulator agent.
* All parameters live in `SimConfig` and can be changed for sensitivity analysis.
* Subscribers keep paying their monthly pass even with very long waits, and there is no capacity limit on
  subscriptions. The LLM agent exploited this simplification (surge strategy); the service-level guardrail and
  the regulator's service-quality rule address it at the governance level.
* The what-if tools assume the rival does not react, so their long-horizon projections are optimistic.
* LLM decisions are stochastic even at the same seed; conclusions must be drawn from multiple runs.
* Experiments use a free-tier API: request limits shape the protocol (N = 3, one seed). With more quota, more
  seeds and runs would tighten the confidence intervals.
