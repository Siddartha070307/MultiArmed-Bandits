A pure NumPy implementation of three classic bandit algorithms, built to learn the exploration vs. exploitation trade-off by measuring it.

Status: Part 1 (core bandits) complete. Part 2 (analysis), Part 3 (LLM router simulation) and the final write-up are still to do.

The problem

An agent faces K slot machines (arms). Each arm pays 1 with a hidden probability and 0 otherwise. Each step, the agent pulls one arm and sees only that arm's reward. It has to find the best arm while losing as little reward as possible along the way.

Exploit: pull the arm that currently looks best.
Explore: pull other arms in case the estimates are wrong.

Performance is measured by regret: on each step, best_prob - prob_of_chosen_arm, summed over time. Lower cumulative regret is better.

Project structure
File	Purpose
env.py	BanditEnv: K Bernoulli arms with hidden probabilities, seeded for reproducibility
agents.py	EpsilonGreedy, UCB1, ThompsonSampling, all with the same interface
run.py	run_experiment() runs an agent over many seeds and plots the results
test_agents.py, test_ucb.py, test_thompson.py	Single-run sanity checks for each agent
Setup and usage
bash
python -m venv .venv
.venv\Scripts\activate        # Windows (use source .venv/bin/activate on Mac/Linux)
pip install numpy matplotlib

python env.py                 # env sanity test
python test_agents.py         # epsilon-greedy sanity check
python run.py                 # full comparison and plots
Implementation
Environment (env.py)
BanditEnv(k=10, seed=0) draws K arm probabilities from Uniform(0, 1) using np.random.default_rng(seed).
pull(arm) returns a Bernoulli reward (1 or 0).
Stores best_prob and best_arm, which only the runner uses to compute regret. Agents never see them.
Agents (agents.py)

All agents expose select_arm() and update(arm, reward). Each has its own random generator, separate from the environment's, so an agent's choices never alter the env's reward draws.

Epsilon-greedy: with probability ε pick a random arm, otherwise the arm with the highest estimate Q. Ties are broken randomly, because plain argmax on an all-zero Q always picks arm 0.
UCB1: pull every arm once, then pick argmax(Q + c * sqrt(ln(t) / N)). The bonus is large for rarely pulled arms and shrinks as an arm is sampled more.
Thompson sampling: keep a Beta(alpha, beta) belief per arm (starting at Beta(1, 1)), sample from each, pick the highest sample. A reward of 1 adds to alpha, a reward of 0 adds to beta.

Estimates use the incremental average: N[a] += 1; Q[a] += (r - Q[a]) / N[a].

Runner (run.py)

For each seed, run_experiment() creates a fresh environment and a fresh agent, plays all steps, and records cumulative regret and the percentage of optimal-arm picks. Results are averaged across seeds. Every agent sees the same environments (same seeds), so the comparison is fair. Agent seeds are offset (seed + 10000) so agent randomness is independent of environment randomness.

Regret is pseudo-regret: it uses the true probability of the chosen arm, not the sampled reward, so it has less noise than regret computed from rewards.

Results

Setup: K = 10, 5,000 steps, Bernoulli arms drawn from Uniform(0, 1), averaged over 100 seeds. Settings: ε = 0.1, UCB c = 1.

Agent	Regret at 1,000	Regret at 5,000	Regret growth per step (last 1,000)	Optimal-arm % (cumulative, at 5,000)
Epsilon-greedy (ε = 0.1)	72.4	256.1	0.0445	73.1
UCB1 (c = 1)	88.6	165.3	0.0119	71.5
Thompson sampling	24.8	34.8	0.0018	88.8

(run.py defaults to 200 seeds, so rerun it and update these numbers if you want the final figures.)

What this shows
Epsilon-greedy regret keeps growing linearly. A fixed ε wastes roughly ε × (K−1)/K of its pulls on non-best arms forever, no matter how much it has learned.
UCB1 and Thompson flatten out, consistent with logarithmic regret.
Thompson sampling wins in this setup, with far lower regret than the other two.
Horizon matters. At 1,000 steps epsilon-greedy has lower regret than UCB1 (72 vs. 89). UCB1 only wins once the run is long enough for its exploration bonus to shrink.
Single-run sanity checks (1,000 steps, seed 42)
Epsilon-greedy (ε = 0.1): pull counts sum to 1,000, best arm (arm 5) pulled most, 90.2% optimal picks. This matches the expected ceiling of about 91% (exploit 90% of the time, plus 1 in 10 random pulls landing on the best arm).
UCB1 with c = 2: arm 5 identified correctly, but only 29.8% optimal picks. At this horizon c = 2 over-explores for rewards in [0, 1], which is why the runner uses c = 1.
Rarely pulled arms have noisy estimates (for example 0.75 from 4 pulls against a true value of 0.45). That uncertainty is exactly what UCB and Thompson sampling account for.
Design notes
Reproducibility: everything is seeded with np.random.default_rng. The same seed always gives the same arms.
Random tie-breaking is used in every agent that takes an argmax.
Separate random generators for the env and each agent.
Known limitations (to address in Part 2)
The environment has no way to set hand-made arm probabilities yet, so close-mean arms can't be tested.
The "% optimal" curve is cumulative, which hides late-stage behavior. An instantaneous version is needed.
No confidence bands across seeds yet.
Only stationary arms are supported. Epsilon-greedy uses a 1/N step size, so it cannot track drifting arms.
UCB c and ε have not been systematically swept. c = 1 was chosen after seeing c = 2 over-explore in one run.

References
Sutton & Barto, Reinforcement Learning: An Introduction, Chapter 2
Auer, Cesa-Bianchi, Fischer (2002), Finite-time Analysis of the Multiarmed Bandit Problem (UCB1)
Thompson (1933); Russo et al., A Tutorial on Thompson Sampling
