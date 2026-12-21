# Multi-Armed Bandits from Scratch

Pure NumPy implementations of epsilon-greedy, UCB1 and Thompson sampling, built to learn the exploration vs. exploitation trade-off by measuring it.

**Status:** Part 1 (core bandits) and Part 2 (analysis) are done. Part 3 (LLM router simulation) is next. Gaps in Part 2 are listed under [Known limitations](#known-limitations).

## The problem

An agent faces K slot machines (arms). Each arm pays 1 with a hidden probability and 0 otherwise. Each step the agent pulls one arm and sees only that arm's reward. It has to find the best arm while losing as little reward as possible.

- **Exploit:** pull the arm that currently looks best.
- **Explore:** pull other arms in case the estimates are wrong.

Performance is measured by **regret**: on each step, `best_prob - prob_of_chosen_arm`, summed over time. Lower cumulative regret is better. This is pseudo-regret (it uses the true probability of the chosen arm, not the sampled reward), so it is less noisy than reward-based regret.

## Project structure

| File | Purpose |
|---|---|
| `env.py` | `BanditEnv` (stationary, optional hand-set `probs`) and `NonStationaryBanditEnv` (arm probabilities drift every step) |
| `agents.py` | `EpsilonGreedy` (fixed or decaying ε, sample-average or constant step size), `UCB1`, `ThompsonSampling` |
| `run.py` | `run_experiment()` and `run_nonstationary_experiment()` run an agent over many seeds; the `__main__` block runs every experiment below and plots six figures with 95% confidence bands |
| `test_agents.py`, `test_ucb.py`, `test_thompson.py` | Single-run sanity checks for each agent |

## Setup and usage

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (use source .venv/bin/activate on Mac/Linux)
pip install numpy matplotlib

python env.py                 # env sanity tests
python test_agents.py         # single-run sanity checks (also test_ucb.py, test_thompson.py)
python run.py                 # all experiments, 200 seeds x 5000 steps, six plots
```

## Implementation

### Environments (`env.py`)
- `BanditEnv(k=10, seed=0, probs=None)`: Bernoulli arms. Probabilities are drawn from Uniform(0, 1) with `np.random.default_rng(seed)`, or set by hand with `probs` (validated to be a non-empty 1D array in [0, 1]). Stores `k`, `best_prob`, `best_arm`.
- `NonStationaryBanditEnv(k=10, seed=0, drift_std=0.01)`: same arms, but `step()` adds Gaussian noise (std `drift_std`) to every arm's probability, clipped to [0, 1], and recomputes `best_prob` and `best_arm`. The runner calls `step()` after each pull, and measures regret against the best arm at the time of the pull.

### Agents (`agents.py`)
All agents expose `select_arm()` and `update(arm, reward)` and use their own random generator, separate from the environment's.

- **Epsilon-greedy:** random arm with probability ε, otherwise the highest `Q`, with random tie-breaking. Options: `decay=True` uses ε_t = max(ε_min, 1/√(t+1)); `alpha=<value>` replaces the `1/N` step with a constant step size, so old rewards fade (for drifting arms).
- **UCB1:** pull every arm once, then `argmax(Q + c * sqrt(ln(t) / N))`. `c` is a constructor argument.
- **Thompson sampling:** Beta(alpha, beta) belief per arm starting at Beta(1, 1); sample each, pick the highest. Reward 1 adds to `alpha`, reward 0 adds to `beta`.

### Runner (`run.py`)
For each seed, creates a fresh environment and a fresh agent, plays all steps and records cumulative regret, cumulative optimal-pick %, and instantaneous optimal-pick (1 if this step chose the current best arm). Results are averaged over seeds, with the standard deviation across seeds kept for confidence bands (`1.96 * std / sqrt(seeds)`). Agent seeds are offset by 10,000 so agent randomness is independent of environment randomness.

Note: with a fixed `probs`, every seed has the *same* arms, and only the reward luck and the agent's choices differ across seeds. With the default uniform draw, each seed has different arms.

## Part 1 results: random arms

Setup: K = 10, arms drawn from Uniform(0, 1), 5,000 steps, 200 seeds, ε = 0.1, UCB `c = 1`.

| Agent | Regret at 1,000 | Regret at 5,000 (95% CI) | Regret growth per step (last 1,000) | Optimal-arm % (last 500 steps) |
|---|---|---|---|---|
| Epsilon-greedy (ε = 0.1) | 72.0 | 249.9 (±10.3) | 0.0430 | 81.0 |
| UCB1 (c = 1) | 87.7 | 166.0 (±4.3) | 0.0124 | 80.6 |
| Thompson sampling | 26.3 | 36.7 (±2.7) | 0.0016 | 93.9 |

- Epsilon-greedy regret keeps growing at a steady rate. A fixed ε wastes roughly ε × (K−1)/K of pulls on non-best arms forever.
- UCB1 bends over and Thompson is nearly flat, consistent with logarithmic regret.
- Epsilon-greedy beats UCB1 at 1,000 steps and loses by 5,000. UCB1 only pays off once its bonus has had time to shrink.
- Single-run check (1,000 steps, seed 42): epsilon-greedy with ε = 0.1 picked the best arm 90.2% of the time, matching the expected ceiling of about 91%. UCB with `c = 2` picked it only 29.8% of the time because it over-explores at that horizon, which motivated the `c` sweep below.

## Part 2 results: analysis

All Part 2 numbers: 5,000 steps, 200 seeds, mean cumulative regret with 95% CI on the final value.

### Hard environment: close means
Arms: nine at 0.50 and one at 0.55 (`probs=[0.5]*9 + [0.55]`). Always picking uniformly at random would give about 225 regret at 5,000 steps (0.045 per step), so that is the baseline to compare against.

| Agent | Regret at 1,000 | Regret at 5,000 (95% CI) | Growth per step (last 1,000) | Optimal-arm % (last 500 steps) |
|---|---|---|---|---|
| Epsilon-greedy, ε = 0.01 | 42.9 | 181.4 (±13.1) | 0.0310 | 38.7 |
| Epsilon-greedy, ε = 0.1 | 39.0 | 144.3 (±12.3) | 0.0219 | 56.7 |
| Epsilon-greedy, ε = 0.3 | 39.7 | 140.0 (±7.8) | 0.0197 | 61.3 |
| Epsilon-greedy, decaying ε | 35.8 | 137.5 (±14.8) | 0.0233 | 53.8 |
| UCB1, c = 0.5 | 38.5 | 142.5 (±5.3) | 0.0199 | 62.9 |
| UCB1, c = 1.0 | 42.9 | 198.3 (±2.0) | 0.0366 | 27.9 |
| UCB1, c = 1.41 | 43.5 | 207.7 (±1.2) | 0.0399 | 20.6 |
| UCB1, c = 2.0 | 44.1 | 214.0 (±0.8) | 0.0420 | 16.1 |
| Thompson sampling | 40.9 | 153.1 (±5.5) | 0.0216 | 58.9 |

What this shows:
- **Nobody has converged at 5,000 steps.** Every agent is still accumulating regret at a steady rate. A back-of-envelope check: telling a 0.55 arm from a 0.50 arm with a standard error of about 0.025 takes roughly 800 pulls of each arm, so about 8,000 pulls across 10 arms, which is more than the 5,000 steps available.
- **UCB's `c` matters a lot here.** Smaller `c` is clearly better (0.5 beats 1.0 beats 1.41 beats 2.0). With `c ≥ 1` the bonus is larger than the 0.05 gap between arms, so UCB keeps exploring and ends up near the random-play baseline of about 225.
- **Epsilon-greedy ε = 0.1, ε = 0.3 and decaying ε are not distinguishable** at this horizon (their confidence intervals overlap). ε = 0.01 is clearly worse, which is consistent with too little exploration to find the one better arm.
- **Thompson sampling, which won in Part 1, is only middle of the pack here.** Which agent wins depends on the problem.

### Non-stationary environment
Arms start uniform in [0, 1] and drift by Gaussian noise with std 0.01 per step (clipped to [0, 1]). Regret is measured against whichever arm is best at the time of each pull.

| Agent | Regret at 1,000 | Regret at 5,000 (95% CI) | Growth per step (last 1,000) | Optimal-arm % (last 500 steps) |
|---|---|---|---|---|
| Epsilon-greedy, sample average (ε = 0.1) | 106.0 | 753.9 (±35.5) | 0.1839 | 25.5 |
| Epsilon-greedy, constant α = 0.01 | 262.9 | 1226.6 (±58.0) | 0.2194 | 22.6 |
| Epsilon-greedy, constant α = 0.1 | 147.5 | 452.4 (±10.9) | 0.0729 | 53.2 |
| Epsilon-greedy, constant α = 0.5 | 106.7 | 504.1 (±7.0) | 0.0973 | 51.0 |

Supplementary run (not in `run.py`; same environment and settings):

| Agent | Regret at 1,000 | Regret at 5,000 (95% CI) | Growth per step (last 1,000) | Optimal-arm % (last 500 steps) |
|---|---|---|---|---|
| UCB1 (c = 1) | 95.9 | 340.0 (±14.1) | 0.0664 | 49.4 |
| Thompson sampling | 70.7 | 553.0 (±27.3) | 0.1451 | 29.1 |

What this shows:
- **The sample-average agent degrades over time.** It is the second-best epsilon-greedy variant at 1,000 steps (106) and the worst of the sensible ones later, with regret growth getting steeper. With a `1/N` step size, each new reward counts for less as `N` grows, so the estimates stop following the drift.
- **Step size has a sweet spot.** α = 0.1 was best, α = 0.5 close behind (noisier estimates), and α = 0.01 was the worst of all: it starts from `Q = 0` and moves only 1% per update, so it is too slow to learn the arms in the first place.
- **Thompson sampling also degrades.** Like the sample-average agent, its Beta counts never forget, and its regret growth (0.145 per step) is similar.
- **UCB1 (c = 1) had the lowest regret in this supplementary run**, ahead of every epsilon-greedy variant. I haven't investigated why; it is a result worth understanding in Part 4.

## Design notes
- Everything is seeded with `np.random.default_rng`, so any run is reproducible.
- Random tie-breaking is used in every agent that takes an argmax.
- Separate random generators for the environment and each agent.
- All agents in a comparison see the same environment seeds.

## Known limitations
- **No 50,000-step runs.** The long-horizon comparison (does the ε ranking change?) is not implemented.
- **Sweeps use only the close-means environment.** The ε and `c` sweeps were not repeated on the random-arm environment.
- **UCB1 and Thompson are not in the non-stationary experiment in `run.py`.** The numbers above for them come from a separate supplementary run, and there is no sliding-window or discounted variant of either.
- **Only one drift level** (`drift_std = 0.01`) was tested.
- Plots are only shown with `plt.show()`, not saved, so they are not embedded in this README.
- The confidence bands only reflect variation across seeds for one configuration, not variation in the choice of settings.

## Roadmap
- [x] **Part 1:** environment, three agents, multi-seed runner, regret and optimal-arm plots
- [x] **Part 2:** ε sweep, decaying ε, UCB `c` sweep, close-means arms, non-stationary arms, confidence bands
- [ ] **Part 2 leftovers:** 50,000-step runs, sweeps on random arms, UCB/Thompson inside `run.py`'s non-stationary runner, save plots as PNG
- [ ] **Part 3:** LLM router simulation (arms are models, reward = quality minus cost), optional LinUCB extension
- [ ] **Part 4:** final write-up: which agent wins in which setting

## References
- Sutton & Barto, *Reinforcement Learning: An Introduction*, Chapter 2
- Auer, Cesa-Bianchi, Fischer (2002), *Finite-time Analysis of the Multiarmed Bandit Problem* (UCB1)
- Russo et al., *A Tutorial on Thompson Sampling*
