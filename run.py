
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
import matplotlib.pyplot as plt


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

    for seed in range(seeds):

        env = RouterEnv(
            lam=lam,
            seed=seed
        )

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
        all_regrets.append(regrets)
        all_costs.append(cumulative_costs)
        all_qualities.append(cumulative_qualities)
        all_optimal_selections.append(cumulative_optimal)


# ==========================================
# 3. MAIN
# ==========================================

if __name__ == "__main__":

    steps = 5000
    seeds = 200

    confidence_multiplier = 1.96 / np.sqrt(seeds)
    x = np.arange(1, steps + 1)

    # ======================================
    # PART A: STATIONARY ENVIRONMENT
    # ======================================

    print("\n========== STATIONARY ENVIRONMENT ==========\n")

    env_kwargs = {
        "probs": [0.50] * 9 + [0.55]
    }

    epsilon_configs = {
        "Epsilon = 0.01": {"epsilon": 0.01},
        "Epsilon = 0.1": {"epsilon": 0.1},
        "Epsilon = 0.3": {"epsilon": 0.3},
        "Decaying Epsilon": {
            "decay": True,
            "epsilon_min": 0.01
        }
    }

    ucb_configs = {
        "UCB c=0.5": {"c": 0.5},
        "UCB c=1.0": {"c": 1.0},
        "UCB c=1.41": {"c": 1.41},
        "UCB c=2.0": {"c": 2.0}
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

    # ======================================
    # PART B: EPSILON SWEEP
    # ======================================

    epsilon_results = {}

    for name, agent_kwargs in epsilon_configs.items():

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

    # ======================================
    # PART C: UCB SWEEP
    # ======================================

    ucb_results = {}

    for name, agent_kwargs in ucb_configs.items():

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

    # ======================================
    # PART D: STATIONARY GRAPHS
    # ======================================

    # Graph 1: Cumulative Regret

    plt.figure(figsize=(10, 6))

    for name, data in results.items():

        mean = data["mean_regret"]
        margin = confidence_multiplier * data["std_regret"]

        plt.plot(x, mean, label=name)
        plt.fill_between(
            x,
            mean - margin,
            mean + margin,
            alpha=0.15
        )

    plt.xlabel("Steps")
    plt.ylabel("Average Cumulative Regret")
    plt.title("Stationary: Cumulative Regret (95% CI)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Graph 2: Cumulative Optimal Selection

    plt.figure(figsize=(10, 6))

    for name, data in results.items():

        mean = data["mean_cumulative_optimal"]
        margin = confidence_multiplier * data["std_cumulative_optimal"]

        plt.plot(x, mean, label=name)
        plt.fill_between(
            x,
            mean - margin,
            mean + margin,
            alpha=0.15
        )

    plt.xlabel("Steps")
    plt.ylabel("Cumulative Optimal Selection (%)")
    plt.title("Stationary: Cumulative Optimal Selection (95% CI)")
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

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
    plt.show()

    # Graph 4: UCB Parameter Sweep

    plt.figure(figsize=(10, 6))

    for name, data in ucb_results.items():

        mean = data["mean_regret"]
        margin = confidence_multiplier * data["std_regret"]

        plt.plot(x, mean, label=name)
        plt.fill_between(
            x,
            mean - margin,
            mean + margin,
            alpha=0.15
        )

    plt.xlabel("Steps")
    plt.ylabel("Average Cumulative Regret")
    plt.title("Stationary: UCB Exploration Parameter Sweep (95% CI)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ======================================
    # PART E: NON-STATIONARY ENVIRONMENT
    # ======================================

    print("\n========== NON-STATIONARY ENVIRONMENT ==========\n")

    nonstationary_env_kwargs = {
        "k": 10,
        "drift_std": 0.01
    }

    nonstationary_algorithms = {

        "Sample Average": {
            "epsilon": 0.1
        },

        "Alpha =0.01": {
            "epsilon": 0.1,
            "alpha": 0.01
        },
        "Alpha = 0.1":{"epsilon": 0.1, "alpha": 0.1},
        "Alpha = 0.5": {"epsilon": 0.1, "alpha": 0.5}
    }

    nonstationary_results = {}

    for name, agent_kwargs in nonstationary_algorithms.items():

        print(f"Running {name}...")

        data = run_nonstationary_experiment(
            EpsilonGreedy,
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

    # ======================================
    # PART F: NON-STATIONARY GRAPHS
    # ======================================

    # Graph 5: Non-stationary Cumulative Regret

    plt.figure(figsize=(10, 6))

    for name, data in nonstationary_results.items():

        mean = data["mean_regret"]
        margin = confidence_multiplier * data["std_regret"]

        plt.plot(x, mean, label=name)

        plt.fill_between(
            x,
            mean - margin,
            mean + margin,
            alpha=0.15
        )

    plt.xlabel("Steps")
    plt.ylabel("Average Cumulative Regret")
    plt.title("Non-Stationary: Cumulative Regret (95% CI)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Graph 6: Non-stationary Cumulative Optimal Selection

    plt.figure(figsize=(10, 6))

    for name, data in nonstationary_results.items():

        mean = data["mean_cumulative_optimal"]
        margin = confidence_multiplier * data["std_cumulative_optimal"]

        plt.plot(x, mean, label=name)

        plt.fill_between(
            x,
            mean - margin,
            mean + margin,
            alpha=0.15
        )

    plt.xlabel("Steps")
    plt.ylabel("Cumulative Optimal Selection (%)")
    plt.title("Non-Stationary: Cumulative Optimal Selection (95% CI)")
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    print("\n========== ALL EXPERIMENTS COMPLETED ==========")
