
import argparse
import json
import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from env import BanditEnv, NonStationaryBanditEnv, RouterEnv

from agents import (
    EpsilonGreedy,
    UCB1,
    ThompsonSampling,
    RouterEpsilonGreedy,
    RouterUCB1,
    RouterThompsonSampling
)


# ==========================================
# 1. STATIONARY EXPERIMENT RUNNER
# ==========================================

def run_experiment(
    agent_class,
    env_kwargs,
    agent_kwargs,
    steps=5000,
    seeds=200
):

    if seeds < 2:
        raise ValueError("At least 2 seeds are required")

    all_regrets = []
    all_cumulative_optimal = []
    all_instantaneous_optimal = []

    

    for seed in range(seeds):

        env = BanditEnv(
            **env_kwargs,
            seed=seed
        )

        agent = agent_class(
            k=env.k,
            **agent_kwargs,
            seed=seed + 10000
        )

        best_arm = env.best_arm
        best_prob = env.best_prob

        regrets = np.zeros(steps)
        cumulative_optimal = np.zeros(steps)
        instantaneous_optimal = np.zeros(steps)

        cumulative_regret = 0
        optimal_count = 0

        for t in range(steps):

            arm = agent.select_arm()

            reward = env.pull(arm)

            agent.update(arm, reward)

            regret = best_prob - env.probs[arm]
            cumulative_regret += regret

            optimal_pick = 1 if arm == best_arm else 0

            optimal_count += optimal_pick

            regrets[t] = cumulative_regret

            cumulative_optimal[t] = (
                optimal_count / (t + 1)
            ) * 100

            instantaneous_optimal[t] = optimal_pick

        all_regrets.append(regrets)
        all_cumulative_optimal.append(cumulative_optimal)
        all_instantaneous_optimal.append(instantaneous_optimal)

    all_regrets = np.array(all_regrets)
    all_cumulative_optimal = np.array(all_cumulative_optimal)
    all_instantaneous_optimal = np.array(all_instantaneous_optimal)

    mean_regret = np.mean(all_regrets, axis=0)

    mean_cumulative_optimal = np.mean(
        all_cumulative_optimal, axis=0
    )

    mean_instantaneous_optimal = np.mean(
        all_instantaneous_optimal, axis=0
    )

    std_regret = np.std(all_regrets, axis=0, ddof=1)

    std_cumulative_optimal = np.std(
        all_cumulative_optimal, axis=0, ddof=1
    )

    std_instantaneous_optimal = np.std(
        all_instantaneous_optimal, axis=0, ddof=1
    )

    return {
        "mean_regret": mean_regret,
        "std_regret": std_regret,

        "mean_cumulative_optimal": mean_cumulative_optimal,
        "std_cumulative_optimal": std_cumulative_optimal,

        "mean_instantaneous_optimal": mean_instantaneous_optimal,
        "std_instantaneous_optimal": std_instantaneous_optimal
    }


# ==========================================
# 2. NON-STATIONARY EXPERIMENT RUNNER
# ==========================================

def run_nonstationary_experiment(
    agent_class,
    env_kwargs,
    agent_kwargs,
    steps=5000,
    seeds=200
):

    if seeds < 2:
        raise ValueError("At least 2 seeds are required")

    all_regrets = []
    all_cumulative_optimal = []
    all_instantaneous_optimal = []

    for seed in range(seeds):

        env = NonStationaryBanditEnv(
            **env_kwargs,
            seed=seed
        )

        agent = agent_class(
            k=env.k,
            **agent_kwargs,
            seed=seed + 10000
        )

        regrets = np.zeros(steps)
        cumulative_optimal = np.zeros(steps)
        instantaneous_optimal = np.zeros(steps)

        cumulative_regret = 0
        optimal_count = 0

        for t in range(steps):

            # Select arm
            arm = agent.select_arm()

            # Get reward using current probability
            reward = env.pull(arm)

            # Update agent
            agent.update(arm, reward)

            # Calculate regret before environment changes
            regret = env.best_prob - env.probs[arm]
            cumulative_regret += regret

            # Check whether selected arm is currently optimal
            optimal_pick = 1 if arm == env.best_arm else 0
            optimal_count += optimal_pick

            regrets[t] = cumulative_regret

            cumulative_optimal[t] = (
                optimal_count / (t + 1)
            ) * 100

            instantaneous_optimal[t] = optimal_pick

            # Change probabilities for the next round
            env.step()

        all_regrets.append(regrets)
        all_cumulative_optimal.append(cumulative_optimal)
        all_instantaneous_optimal.append(instantaneous_optimal)

    all_regrets = np.array(all_regrets)
    all_cumulative_optimal = np.array(all_cumulative_optimal)
    all_instantaneous_optimal = np.array(all_instantaneous_optimal)

    return {
        "mean_regret": np.mean(all_regrets, axis=0),
        "std_regret": np.std(all_regrets, axis=0, ddof=1),

        "mean_cumulative_optimal": np.mean(
            all_cumulative_optimal, axis=0
        ),

        "std_cumulative_optimal": np.std(
            all_cumulative_optimal, axis=0, ddof=1
        ),

        "mean_instantaneous_optimal": np.mean(
            all_instantaneous_optimal, axis=0
        ),

        "std_instantaneous_optimal": np.std(
            all_instantaneous_optimal, axis=0, ddof=1
        )
    }


# ==========================================
# 3. COST-AWARE ROUTER EXPERIMENT RUNNER
# ==========================================

def run_router_experiment(
    agent_class,
    agent_kwargs,
    lam,
    steps=5000,
    seeds=200
):
    if seeds < 2:
        raise ValueError("At least 2 seeds are required")

    all_regrets = []
    all_costs = []
    all_qualities = []
    all_optimal_selections = []
    all_instantaneous_optimal = []

    best_arm = None

    for seed in range(seeds):

        env = RouterEnv(
            lam=lam,
            seed=seed
        )

        best_arm = int(env.best_arm)

        if agent_class == RouterThompsonSampling:
            agent = agent_class(
                k=env.k,
                costs=env.costs,
                lam=lam,
                **agent_kwargs,
                seed=seed + 10000
            )
        else:
            agent = agent_class(
                k=env.k,
                **agent_kwargs,
                seed=seed + 10000
            )

        regrets = np.zeros(steps)
        cumulative_costs = np.zeros(steps)
        cumulative_qualities = np.zeros(steps)
        cumulative_optimal = np.zeros(steps)
        instantaneous_optimal = np.zeros(steps)

        cumulative_regret = 0
        total_cost = 0
        total_quality = 0
        optimal_count = 0

        for t in range(steps):

            # 1. Select a model
            arm = agent.select_arm()

            # 2. Observe its binary quality
            quality = env.pull(arm)

            # 3. Update the agent
            if agent_class == RouterThompsonSampling:
                agent.update(arm, quality)
            else:
                agent.update(
                    arm,
                    quality,
                    env.costs[arm],
                    lam
                )

            # 4. Calculate pseudo-regret
            regret = (
                env.best_reward - env.expected_rewards[arm]
            )

            cumulative_regret += regret

            # 5. Track actual cost and observed quality
            total_cost += env.costs[arm]
            total_quality += quality

            # 6. Track optimal model selections
            optimal_pick = 1 if arm == env.best_arm else 0
            optimal_count += optimal_pick

            # 7. Store cumulative metrics
            regrets[t] = cumulative_regret
            cumulative_costs[t] = total_cost
            cumulative_qualities[t] = total_quality / (t + 1)
            cumulative_optimal[t] = (
                optimal_count / (t + 1)
            ) * 100
            instantaneous_optimal[t] = optimal_pick

        all_regrets.append(regrets)
        all_costs.append(cumulative_costs)
        all_qualities.append(cumulative_qualities)
        all_optimal_selections.append(cumulative_optimal)
        all_instantaneous_optimal.append(instantaneous_optimal)

    all_regrets = np.array(all_regrets)
    all_costs = np.array(all_costs)
    all_qualities = np.array(all_qualities)
    all_optimal_selections = np.array(all_optimal_selections)
    all_instantaneous_optimal = np.array(all_instantaneous_optimal)

    return {
        "mean_regret": np.mean(all_regrets, axis=0),
        "std_regret": np.std(all_regrets, axis=0, ddof=1),

        "mean_cost": np.mean(all_costs, axis=0),
        "std_cost": np.std(all_costs, axis=0, ddof=1),

        "mean_quality": np.mean(all_qualities, axis=0),
        "std_quality": np.std(all_qualities, axis=0, ddof=1),

        "mean_cumulative_optimal": np.mean(
            all_optimal_selections, axis=0
        ),
        "std_cumulative_optimal": np.std(
            all_optimal_selections, axis=0, ddof=1
        ),

        "mean_instantaneous_optimal": np.mean(
            all_instantaneous_optimal, axis=0
        ),
        "std_instantaneous_optimal": np.std(
            all_instantaneous_optimal, axis=0, ddof=1
        ),

        "best_arm": best_arm
    }


def _save_figure(filename):
    os.makedirs("figures", exist_ok=True)
    path = os.path.join("figures", filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved figure to {path}")


def _save_results(filename, payload):
    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved results to {path}")


def _regret_growth_per_step(mean_regret, window=1000):
    if len(mean_regret) > window:
        return float(
            (mean_regret[-1] - mean_regret[-1 - window]) / window
        )
    steps_span = max(1, len(mean_regret) - 1)
    return float((mean_regret[-1] - mean_regret[0]) / steps_span)


def run_router_study(
    steps=5000,
    seeds=200,
    sweep_steps=3000,
    sweep_seeds=50
):
    print("\n========== COST-AWARE LLM ROUTER STUDY ==========\n")

    os.makedirs("results", exist_ok=True)

    router_agents = {
        "RouterEpsilonGreedy": (
            RouterEpsilonGreedy,
            {"epsilon": 0.1}
        ),
        "RouterUCB1": (
            RouterUCB1,
            {"c": 1}
        ),
        "RouterThompsonSampling": (
            RouterThompsonSampling,
            {}
        )
    }

    expected_best_arms = {
        0.2: 2,
        1.0: 1,
        3.0: 0
    }

    confidence_multiplier = 1.96 / np.sqrt(seeds)
    x = np.arange(1, steps + 1)
    last_window = min(500, steps)

    main_results = {}

    for lam, expected_arm in expected_best_arms.items():
        print(f"\n--- Lambda = {lam} ---")

        lam_results = {}
        table_rows = {}

        for name, (agent_class, agent_kwargs) in router_agents.items():
            print(f"Running {name} (lambda={lam})...")
            data = run_router_experiment(
                agent_class,
                agent_kwargs,
                lam=lam,
                steps=steps,
                seeds=seeds
            )
            lam_results[name] = data

            best_arm = data["best_arm"]
            assert best_arm == expected_arm, (
                f"Expected best_arm={expected_arm} for lam={lam}, "
                f"got {best_arm}"
            )

            final_regret = float(data["mean_regret"][-1])
            final_regret_ci = float(
                confidence_multiplier * data["std_regret"][-1]
            )
            total_cost = float(data["mean_cost"][-1])
            total_cost_ci = float(
                confidence_multiplier * data["std_cost"][-1]
            )
            avg_quality = float(data["mean_quality"][-1])
            avg_quality_ci = float(
                confidence_multiplier * data["std_quality"][-1]
            )
            opt_last_500 = float(
                np.mean(data["mean_instantaneous_optimal"][-last_window:]) * 100
            )
            cum_opt = float(data["mean_cumulative_optimal"][-1])
            growth_last_1000 = _regret_growth_per_step(data["mean_regret"])
            regret_at_1000 = (
                float(data["mean_regret"][999])
                if len(data["mean_regret"]) >= 1000
                else None
            )

            table_rows[name] = {
                "final_regret": final_regret,
                "final_regret_ci95": final_regret_ci,
                "regret_at_1000": regret_at_1000,
                "growth_per_step_last_1000": growth_last_1000,
                "optimal_pct": opt_last_500,
                "optimal_pct_last_500": opt_last_500,
                "final_cumulative_optimal_pct": cum_opt,
                "cost": total_cost,
                "total_cost": total_cost,
                "total_cost_ci95": total_cost_ci,
                "quality": avg_quality,
                "average_quality": avg_quality,
                "average_quality_ci95": avg_quality_ci
            }

        best_arm = next(iter(lam_results.values()))["best_arm"]
        print(f"Verified best arm for lambda={lam}: {best_arm} (expected {expected_arm})")

        print(
            f"{'Agent':<26} {'Final Regret':>18} {'Total Cost':>12} "
            f"{'Avg Quality':>12} {'Opt % (last 500)':>18}"
        )
        print("-" * 90)
        for name, row in table_rows.items():
            regret_str = f"{row['final_regret']:.2f} (+/-{row['final_regret_ci95']:.2f})"
            print(
                f"{name:<26} {regret_str:>18} {row['total_cost']:>12.2f} "
                f"{row['average_quality']:>12.4f} {row['optimal_pct_last_500']:>17.2f}%"
            )

        table_payload = {
            "lam": lam,
            "best_arm": best_arm,
            "steps": steps,
            "seeds": seeds,
            "agents": table_rows
        }
        _save_results(f"router_lambda_{lam}.json", table_payload)

        main_results[lam] = lam_results

        plt.figure(figsize=(10, 6))
        for name, data in lam_results.items():
            mean = data["mean_regret"]
            margin = confidence_multiplier * data["std_regret"]
            plt.plot(x, mean, label=name)
            plt.fill_between(x, mean - margin, mean + margin, alpha=0.15)

        plt.xlabel("Steps")
        plt.ylabel("Average Cumulative Regret")
        plt.title(f"Router Cumulative Regret (lambda={lam}, best arm={best_arm}, 95% CI)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        _save_figure(f"router_regret_lambda_{lam}.png")

    # Lambda grid sweep: 0 to 4 in steps of 0.25
    lambdas = np.round(np.arange(0.0, 4.01, 0.25), 2)
    sweep_ci_mult = 1.96 / np.sqrt(sweep_seeds)
    sweep_regrets = {name: [] for name in router_agents}
    sweep_cis = {name: [] for name in router_agents}
    sweep_best_arms = []

    print(f"\n--- Lambda Grid Sweep (steps={sweep_steps}, seeds={sweep_seeds}) ---")
    for lam_val in lambdas:
        lam_float = float(lam_val)
        lam_best_arm = None
        for name, (agent_class, agent_kwargs) in router_agents.items():
            data = run_router_experiment(
                agent_class,
                agent_kwargs,
                lam=lam_float,
                steps=sweep_steps,
                seeds=sweep_seeds
            )
            sweep_regrets[name].append(float(data["mean_regret"][-1]))
            sweep_cis[name].append(float(sweep_ci_mult * data["std_regret"][-1]))
            lam_best_arm = data["best_arm"]
        sweep_best_arms.append(lam_best_arm)
        print(f"lambda={lam_float:.2f} -> best arm={lam_best_arm}")

    sweep_payload = {
        "lambdas": [float(v) for v in lambdas],
        "best_arms": sweep_best_arms,
        "crossovers": [0.4, 1.33],
        "steps": sweep_steps,
        "seeds": sweep_seeds,
        "final_regret": sweep_regrets,
        "final_regret_ci95": sweep_cis
    }
    _save_results("router_lambda_sweep.json", sweep_payload)

    plt.figure(figsize=(10, 6))
    for name in router_agents:
        means = np.array(sweep_regrets[name])
        margins = np.array(sweep_cis[name])
        plt.plot(lambdas, means, marker="o", label=name)
        plt.fill_between(lambdas, means - margins, means + margins, alpha=0.15)

    plt.axvline(0.4, color="gray", linestyle="--", alpha=0.8, label="Crossover (0.4, 1.33)")
    plt.axvline(4.0 / 3.0, color="gray", linestyle="--", alpha=0.8)

    y_max = max(max(vals) for vals in sweep_regrets.values())
    plt.text(0.18, y_max * 0.95, "Best: Arm 2", ha="center", va="top", fontsize=9)
    plt.text(0.86, y_max * 0.95, "Best: Arm 1", ha="center", va="top", fontsize=9)
    plt.text(2.65, y_max * 0.95, "Best: Arm 0", ha="center", va="top", fontsize=9)

    for idx, (lam_val, arm_idx) in enumerate(zip(lambdas, sweep_best_arms)):
        top_y = max(sweep_regrets[n][idx] for n in router_agents)
        plt.annotate(
            f"A{arm_idx}",
            (lam_val, top_y),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=7,
            color="dimgray"
        )

    plt.xlabel("Lambda (Cost Penalty)")
    plt.ylabel(f"Final Cumulative Regret (step {sweep_steps})")
    plt.title("Router Final Regret vs Lambda (95% CI)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    _save_figure("router_regret_vs_lambda.png")

    return {
        "main": main_results,
        "sweep": sweep_payload
    }


EPSILON_SWEEP_CONFIGS = {
    "Epsilon = 0.01": {"epsilon": 0.01},
    "Epsilon = 0.1": {"epsilon": 0.1},
    "Epsilon = 0.3": {"epsilon": 0.3},
    "Decaying Epsilon": {
        "decay": True,
        "epsilon_min": 0.01
    }
}

UCB_SWEEP_CONFIGS = {
    "UCB c=0.5": {"c": 0.5},
    "UCB c=1.0": {"c": 1.0},
    "UCB c=1.41": {"c": 1.41},
    "UCB c=2.0": {"c": 2.0}
}


def _plot_regret_curves(results_dict, steps, seeds, title, filename):
    x = np.arange(1, steps + 1)
    confidence_multiplier = 1.96 / np.sqrt(seeds)

    plt.figure(figsize=(10, 6))
    for name, data in results_dict.items():
        mean = data["mean_regret"]
        margin = confidence_multiplier * data["std_regret"]
        plt.plot(x, mean, label=name)
        plt.fill_between(x, mean - margin, mean + margin, alpha=0.15)

    plt.xlabel("Steps")
    plt.ylabel("Average Cumulative Regret")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    _save_figure(filename)


def _summarize_bandit_results(results_dict, steps, seeds):
    confidence_multiplier = 1.96 / np.sqrt(seeds)
    last_window = min(500, steps)
    rows = {}

    print(
        f"{'Agent':<26} {'Final Regret':>20} {'Growth/Step':>14} "
        f"{'Opt % (last 500)':>18}"
    )
    print("-" * 82)
    for name, data in results_dict.items():
        final_regret = float(data["mean_regret"][-1])
        final_regret_ci = float(
            confidence_multiplier * data["std_regret"][-1]
        )
        regret_at_1000 = (
            float(data["mean_regret"][999])
            if len(data["mean_regret"]) >= 1000
            else None
        )
        growth = _regret_growth_per_step(data["mean_regret"])
        opt_last_500 = float(
            np.mean(data["mean_instantaneous_optimal"][-last_window:]) * 100
        )
        cum_opt = float(data["mean_cumulative_optimal"][-1])
        rows[name] = {
            "final_regret": final_regret,
            "final_regret_ci95": final_regret_ci,
            "regret_at_1000": regret_at_1000,
            "growth_per_step_last_1000": growth,
            "optimal_pct": opt_last_500,
            "optimal_pct_last_500": opt_last_500,
            "final_cumulative_optimal_pct": cum_opt,
            "cost": None,
            "quality": None
        }
        regret_str = f"{final_regret:.2f} (+/-{final_regret_ci:.2f})"
        print(
            f"{name:<26} {regret_str:>20} {growth:>14.4f} "
            f"{opt_last_500:>17.2f}%"
        )

    return rows


def _run_sweeps(env_kwargs, steps, seeds, title_prefix, file_prefix):
    epsilon_results = {}
    for name, agent_kwargs in EPSILON_SWEEP_CONFIGS.items():
        print(f"Running {name}...")
        epsilon_results[name] = run_experiment(
            EpsilonGreedy,
            env_kwargs,
            agent_kwargs,
            steps=steps,
            seeds=seeds
        )

    print(f"\n--- {title_prefix}: Epsilon Sweep Summary ---")
    epsilon_summary = _summarize_bandit_results(epsilon_results, steps, seeds)
    _save_results(
        f"{file_prefix}_epsilon_sweep.json",
        {
            "steps": steps,
            "seeds": seeds,
            "env_kwargs": env_kwargs,
            "agents": epsilon_summary
        }
    )
    _plot_regret_curves(
        epsilon_results,
        steps,
        seeds,
        f"{title_prefix}: Epsilon Sweep (95% CI)",
        f"{file_prefix}_epsilon_sweep.png"
    )

    ucb_results = {}
    for name, agent_kwargs in UCB_SWEEP_CONFIGS.items():
        print(f"Running {name}...")
        ucb_results[name] = run_experiment(
            UCB1,
            env_kwargs,
            agent_kwargs,
            steps=steps,
            seeds=seeds
        )

    print(f"\n--- {title_prefix}: UCB1 c Sweep Summary ---")
    ucb_summary = _summarize_bandit_results(ucb_results, steps, seeds)
    _save_results(
        f"{file_prefix}_ucb_sweep.json",
        {
            "steps": steps,
            "seeds": seeds,
            "env_kwargs": env_kwargs,
            "agents": ucb_summary
        }
    )
    _plot_regret_curves(
        ucb_results,
        steps,
        seeds,
        f"{title_prefix}: UCB1 Exploration Parameter Sweep (95% CI)",
        f"{file_prefix}_ucb_sweep.png"
    )

    return {
        "epsilon_results": epsilon_results,
        "ucb_results": ucb_results,
        "epsilon_summary": epsilon_summary,
        "ucb_summary": ucb_summary
    }


def run_long_horizon(steps=50000, seeds=50):
    print(f"\n========== LONG HORIZON: CLOSE MEANS (steps={steps}, seeds={seeds}) ==========\n")
    env_kwargs = {"probs": [0.50] * 9 + [0.55]}
    return _run_sweeps(
        env_kwargs,
        steps=steps,
        seeds=seeds,
        title_prefix="Long-Horizon Close-Means",
        file_prefix="long_horizon"
    )


def run_random_arm_sweeps(steps=5000, seeds=200):
    print(f"\n========== RANDOM ARMS SWEEPS (steps={steps}, seeds={seeds}) ==========\n")
    env_kwargs = {"k": 10}
    return _run_sweeps(
        env_kwargs,
        steps=steps,
        seeds=seeds,
        title_prefix="Random Arms (k=10)",
        file_prefix="random_arms"
    )


def run_nonstationary_study(steps=5000, seeds=200):
    print("\n========== NON-STATIONARY ENVIRONMENT ==========\n")

    nonstationary_env_kwargs = {
        "k": 10,
        "drift_std": 0.01
    }

    nonstationary_algorithms = {
        "Sample Average": (
            EpsilonGreedy,
            {"epsilon": 0.1}
        ),
        "Alpha = 0.01": (
            EpsilonGreedy,
            {"epsilon": 0.1, "alpha": 0.01}
        ),
        "Alpha = 0.1": (
            EpsilonGreedy,
            {"epsilon": 0.1, "alpha": 0.1}
        ),
        "Alpha = 0.5": (
            EpsilonGreedy,
            {"epsilon": 0.1, "alpha": 0.5}
        ),
        "UCB1 (c=1)": (
            UCB1,
            {"c": 1}
        ),
        "Thompson Sampling": (
            ThompsonSampling,
            {}
        )
    }

    nonstationary_results = {}

    for name, (agent_class, agent_kwargs) in nonstationary_algorithms.items():
        print(f"Running {name}...")
        data = run_nonstationary_experiment(
            agent_class,
            nonstationary_env_kwargs,
            agent_kwargs,
            steps,
            seeds
        )
        nonstationary_results[name] = data

        print("Final cumulative regret:", data["mean_regret"][-1])
        print(
            "Final cumulative optimal selection percentage:",
            data["mean_cumulative_optimal"][-1]
        )
        print(
            "Final instantaneous optimal selection percentage:",
            data["mean_instantaneous_optimal"][-1] * 100
        )
        print("-" * 40)

    summary = _summarize_bandit_results(nonstationary_results, steps, seeds)
    _save_results(
        "nonstationary.json",
        {
            "steps": steps,
            "seeds": seeds,
            "env_kwargs": nonstationary_env_kwargs,
            "agents": summary
        }
    )

    confidence_multiplier = 1.96 / np.sqrt(seeds)
    x = np.arange(1, steps + 1)

    _plot_regret_curves(
        nonstationary_results,
        steps,
        seeds,
        "Non-Stationary: Cumulative Regret (95% CI)",
        "nonstationary_regret.png"
    )

    plt.figure(figsize=(10, 6))
    for name, data in nonstationary_results.items():
        mean = data["mean_cumulative_optimal"]
        margin = confidence_multiplier * data["std_cumulative_optimal"]
        plt.plot(x, mean, label=name)
        plt.fill_between(x, mean - margin, mean + margin, alpha=0.15)

    plt.xlabel("Steps")
    plt.ylabel("Cumulative Optimal Selection (%)")
    plt.title("Non-Stationary: Cumulative Optimal Selection (95% CI)")
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    _save_figure("nonstationary_optimal_selection.png")

    return {
        "results": nonstationary_results,
        "summary": summary
    }


def run_stationary_study(steps=5000, seeds=200):
    confidence_multiplier = 1.96 / np.sqrt(seeds)
    x = np.arange(1, steps + 1)

    print("\n========== STATIONARY ENVIRONMENT ==========\n")

    env_kwargs = {
        "probs": [0.50] * 9 + [0.55]
    }

    algorithms = {
        "Epsilon-Greedy": (
            EpsilonGreedy,
            {"epsilon": 0.1}
        ),
        "UCB1": (
            UCB1,
            {"c": 1}
        ),
        "Thompson Sampling": (
            ThompsonSampling,
            {}
        )
    }

    results = {}

    for name, (agent_class, agent_kwargs) in algorithms.items():
        print(f"Running {name}...")
        data = run_experiment(
            agent_class,
            env_kwargs,
            agent_kwargs,
            steps,
            seeds
        )
        results[name] = data

        print("Final cumulative regret:", data["mean_regret"][-1])
        print(
            "Final cumulative optimal selection percentage:",
            data["mean_cumulative_optimal"][-1]
        )
        print(
            "Final instantaneous optimal selection percentage:",
            data["mean_instantaneous_optimal"][-1] * 100
        )
        print("-" * 40)

    main_summary = _summarize_bandit_results(results, steps, seeds)
    _save_results(
        "stationary_main.json",
        {
            "steps": steps,
            "seeds": seeds,
            "env_kwargs": env_kwargs,
            "agents": main_summary
        }
    )

    epsilon_results = {}
    for name, agent_kwargs in EPSILON_SWEEP_CONFIGS.items():
        print(f"Running {name}...")
        data = run_experiment(
            EpsilonGreedy,
            env_kwargs,
            agent_kwargs,
            steps,
            seeds
        )
        epsilon_results[name] = data
        print("Final cumulative regret:", data["mean_regret"][-1])
        print("-" * 40)

    epsilon_summary = _summarize_bandit_results(epsilon_results, steps, seeds)
    _save_results(
        "stationary_epsilon_sweep.json",
        {
            "steps": steps,
            "seeds": seeds,
            "env_kwargs": env_kwargs,
            "agents": epsilon_summary
        }
    )

    ucb_results = {}
    for name, agent_kwargs in UCB_SWEEP_CONFIGS.items():
        print(f"Running {name}...")
        data = run_experiment(
            UCB1,
            env_kwargs,
            agent_kwargs,
            steps,
            seeds
        )
        ucb_results[name] = data
        print("Final cumulative regret:", data["mean_regret"][-1])
        print("-" * 40)

    ucb_summary = _summarize_bandit_results(ucb_results, steps, seeds)
    _save_results(
        "stationary_ucb_sweep.json",
        {
            "steps": steps,
            "seeds": seeds,
            "env_kwargs": env_kwargs,
            "agents": ucb_summary
        }
    )

    # Graph 1: Cumulative Regret
    _plot_regret_curves(
        results,
        steps,
        seeds,
        "Stationary: Cumulative Regret (95% CI)",
        "stationary_regret.png"
    )

    # Graph 2: Cumulative Optimal Selection
    plt.figure(figsize=(10, 6))
    for name, data in results.items():
        mean = data["mean_cumulative_optimal"]
        margin = confidence_multiplier * data["std_cumulative_optimal"]
        plt.plot(x, mean, label=name)
        plt.fill_between(x, mean - margin, mean + margin, alpha=0.15)

    plt.xlabel("Steps")
    plt.ylabel("Cumulative Optimal Selection (%)")
    plt.title("Stationary: Cumulative Optimal Selection (95% CI)")
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    _save_figure("stationary_cumulative_optimal.png")

    # Graph 3: Instantaneous Optimal Selection
    plt.figure(figsize=(10, 6))
    for name, data in results.items():
        mean = data["mean_instantaneous_optimal"]
        margin = confidence_multiplier * data["std_instantaneous_optimal"]
        plt.plot(x, mean * 100, label=name)
        plt.fill_between(
            x,
            (mean - margin) * 100,
            (mean + margin) * 100,
            alpha=0.15
        )

    plt.xlabel("Steps")
    plt.ylabel("Instantaneous Optimal Selection (%)")
    plt.title("Stationary: Instantaneous Optimal Selection (95% CI)")
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    _save_figure("stationary_instantaneous_optimal.png")

    # Graph 4: UCB Parameter Sweep
    _plot_regret_curves(
        ucb_results,
        steps,
        seeds,
        "Stationary: UCB Exploration Parameter Sweep (95% CI)",
        "stationary_ucb_sweep.png"
    )

    return {
        "results": results,
        "epsilon_results": epsilon_results,
        "ucb_results": ucb_results
    }


# ==========================================
# 3. MAIN
# ==========================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run multi-armed bandit experiments and save figures/tables."
    )
    parser.add_argument(
        "--part",
        choices=["router", "long", "random", "nonstationary", "all"],
        default="all",
        help="Experiment suite to run (default: all)"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="Override number of seeds"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Override number of steps"
    )
    args = parser.parse_args()

    def _resolve(default_steps, default_seeds):
        return (
            args.steps if args.steps is not None else default_steps,
            args.seeds if args.seeds is not None else default_seeds
        )

    total_start = time.perf_counter()

    if args.part == "all":
        s_steps, s_seeds = _resolve(5000, 200)
        t0 = time.perf_counter()
        run_stationary_study(steps=s_steps, seeds=s_seeds)
        print(f"Stationary runtime: {time.perf_counter() - t0:.2f}s")

    if args.part in ("nonstationary", "all"):
        ns_steps, ns_seeds = _resolve(5000, 200)
        t0 = time.perf_counter()
        run_nonstationary_study(steps=ns_steps, seeds=ns_seeds)
        print(f"Non-stationary runtime: {time.perf_counter() - t0:.2f}s")

    if args.part in ("long", "all"):
        lh_steps, lh_seeds = _resolve(50000, 50)
        t0 = time.perf_counter()
        run_long_horizon(steps=lh_steps, seeds=lh_seeds)
        print(f"Long-horizon runtime: {time.perf_counter() - t0:.2f}s")

    if args.part in ("random", "all"):
        ra_steps, ra_seeds = _resolve(5000, 200)
        t0 = time.perf_counter()
        run_random_arm_sweeps(steps=ra_steps, seeds=ra_seeds)
        print(f"Random-arms runtime: {time.perf_counter() - t0:.2f}s")

    if args.part in ("router", "all"):
        r_steps, r_seeds = _resolve(5000, 200)
        sw_steps, sw_seeds = _resolve(3000, 50)
        t0 = time.perf_counter()
        run_router_study(
            steps=r_steps,
            seeds=r_seeds,
            sweep_steps=sw_steps,
            sweep_seeds=sw_seeds
        )
        print(f"Router runtime: {time.perf_counter() - t0:.2f}s")

    print(
        f"\n========== COMPLETED (--part {args.part}) in "
        f"{time.perf_counter() - total_start:.2f}s =========="
    )
