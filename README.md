# MomentumBot

A reinforcement-learning trading agent for DOGE/USDT perpetual futures, and the honest
simulation engine built to find out whether it actually works.

It does not. That is the result, and establishing it rigorously was the point.

## The headline result

On a 5-minute horizon a directional edge does exist in the data — but it is **two to four
times smaller than transaction costs**. Four independent methods agree on this, so no
reward function, network architecture or feature set can close the gap; the gap is not a
modelling failure, it is the market.

Along the way the project found and quantified a bug in its own earlier simulator:
lookahead in feature computation combined with idealised stop-order fills was inflating
results by roughly **0.23% per trade**. At the trade frequencies involved, that artefact
alone was large enough to turn a losing strategy into an apparently profitable one.

That finding is why this repository leads with its simulator rather than its agent.

## Why an engine from scratch

Reinforcement learning results are only as trustworthy as the environment that produced
them, and the standard failure mode is silent: a simulator that peeks one bar ahead or
fills a stop at exactly the requested price produces a beautiful equity curve and no
warning. Rather than trust an off-the-shelf backtester, the engine here is written
against 1-minute bars with two rules held absolutely:

- **No lookahead.** A feature available at bar *t* is computed only from bars ≤ *t*.
- **No idealised fills.** Stops slip, limits may not fill, and the simulator says so.

219 deterministic tests exist to keep those rules true as the code changes.

## Architecture

| Package | Responsibility |
|---|---|
| `engine/` | Simulation core: `simulator`, `environment`, `orders`, `fills`, `portfolio`, `state`, `loader` |
| `engine/levels/` | Market-structure detection: swings, level formation, breaks, consolidation, registry |
| `engine/features/` | 23 causal indicators, normalised by average true range |
| `engine/rl/` | `trading_env` — the Gymnasium environment wrapping the simulator |
| `engine/strategy/` | Rule-based baselines: `trend`, `level_straddle`, plus reporting |
| `instruments/` | Bybit data download and trading-universe selection |
| `viz/` | Browser-based replay visualiser for inspecting individual episodes |
| `examples/` | Research probes and runnable experiments |
| `docs/thesis/` | Full written thesis, figures and presentation |
| `docs/superpowers/` | Design specs and implementation plans for each subsystem |

Normalising features by ATR rather than by price is what makes the state space portable
across volatility regimes: an agent trained on a calm month otherwise reads a volatile one
as permanently extreme.

The rule-based strategies are not decoration. They are the control group — an RL agent
that cannot beat a simple trend rule has not learned anything worth deploying.

## Method

| | |
|---|---|
| Instrument | DOGE/USDT perpetual futures, Bybit |
| Data | 18 months of 1-minute bars via the Bybit API |
| Algorithm | MaskablePPO (`stable-baselines3-contrib`) |
| Environment | Gymnasium |
| Reward | Six variants explored in sequence |
| Language | Python 3.12 |

Action masking matters here: many actions are invalid in a given state — closing a
position that is not open, for instance — and masking them removes an entire class of
wasted exploration.

## Tests

```bash
python -m pytest -q
```

219 tests. 217 pass on a clean clone; the remaining two exercise the horizon-student probe
and require downloaded market data, which is not committed. Run
`instruments/bybit_download.py` first if you want those.

## Thesis

The full write-up lives in [`docs/thesis/thesis.md`](docs/thesis/thesis.md) — problem
framing, the simulator post-mortem, the reward-function iterations and the diagnosis of
why the agent does not turn a profit.

Submitted at HSE University, 2026.

## Stack

Python 3.12 · PyTorch · stable-baselines3-contrib · Gymnasium · pandas · pytest

---

*Research code. Not investment advice, and explicitly not a profitable strategy.*
