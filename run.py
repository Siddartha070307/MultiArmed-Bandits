import numpy as np
from env import BanditEnv
from agents import EpsilonGreedy, UCB1, ThompsonSampling
import matplotlib.pyplot as plt


def run_experiment(
    agent_class,
    env_kwargs,
    agent_kwargs,
    steps=5000,
    seeds=200
):
    if seeds < 2:
        raise ValueError("At least 2 seeds are required")

    # Store results from every seed
    all_regrets = []
    all_cumulative_optimal = []
    all_instantaneous_optimal = []

    for seed in range(seeds):
        # Create a fresh environment
        env = BanditEnv(
            **env_kwargs,
            seed=seed
        )

        # Create a fresh agent
        agent = agent_class(
            k=env.k,
            **agent_kwargs,
            seed=seed + 10000
        )

        # Find the true best arm
        best_arm = env.best_arm
        best_prob = env.best_prob

        # Store results for this experiment
        regrets = np.zeros(steps)
        cumulative_optimal = np.zeros(steps)
        instantaneous_optimal = np.zeros(steps)

        cumulative_regret = 0
        optimal_count = 0

        for t in range(steps):
            # Agent selects an arm
            arm = agent.select_arm()

            # Environment returns reward
            reward = env.pull(arm)

            # Agent learns
            agent.update(arm, reward)

            regret = best_prob - env.probs[arm]
            cumulative_regret += regret

            optimal_pick = 1 if arm == best_arm else 0

            optimal_count += optimal_pick
            regrets[t] = cumulative_regret

            # Record cumulative optimal selection percentage
            cumulative_optimal[t] = (
                optimal_count / (t + 1)
            ) * 100

            # Record instantaneous optimal selection
            instantaneous_optimal[t] = optimal_pick

        all_regrets.append(regrets)
        all_cumulative_optimal.append(cumulative_optimal)
        all_instantaneous_optimal.append(instantaneous_optimal)

    # Convert lists into NumPy arrays
    all_regrets = np.array(all_regrets)
    all_cumulative_optimal = np.array(all_cumulative_optimal)
    all_instantaneous_optimal = np.array(all_instantaneous_optimal)

    # Calculate means across seeds
    mean_regret = np.mean(all_regrets, axis=0)

    mean_cumulative_optimal = np.mean(
        all_cumulative_optimal, axis=0
    )

    mean_instantaneous_optimal = np.mean(
        all_instantaneous_optimal, axis=0
    )

    # Calculate standard deviations across seeds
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


if __name__ == "__main__":

    env_kwargs = {"probs": [0.50] * 9 + [0.55]}
    steps = 5000
    seeds = 200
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

        print(
            "Final cumulative regret:",
            data["mean_regret"][-1]
        )

        print(
            "Final cumulative optimal selection percentage:",
            data["mean_cumulative_optimal"][-1]
        )

        print(
            "Final instantaneous optimal selection percentage:",
            data["mean_instantaneous_optimal"][-1] * 100
        )

        print("-" * 40)
            # --------------------------------
    # Epsilon Sweep Experiment
    # --------------------------------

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

        print(
            "Final cumulative regret:",
            data["mean_regret"][-1]
        )

        print("-" * 40)
    # --------------------------------
    # UCB Parameter Sweep
    # --------------------------------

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

        print(
            "Final cumulative regret:",
            data["mean_regret"][-1]
        )

        print("-" * 40)
    # X-axis
    x = np.arange(1, steps + 1)

    # 95% confidence interval multiplier
    confidence_multiplier = 1.96 / np.sqrt(seeds)

    # --------------------------------
    # Graph 1: Cumulative Regret
    # --------------------------------

    plt.figure(figsize=(10, 6))

    for name, data in results.items():

        mean = data["mean_regret"]
        std = data["std_regret"]

        margin = confidence_multiplier * std

        plt.plot(x, mean, label=name)

        plt.fill_between(
            x,
            mean - margin,
            mean + margin,
            alpha=0.15
        )

    plt.xlabel("Steps")
    plt.ylabel("Average Cumulative Regret")
    plt.title("Cumulative Regret Comparison (95% CI)")
    plt.xlim(0, steps)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    # --------------------------------
    # Graph 2: Cumulative Optimal Selection
    # --------------------------------

    plt.figure(figsize=(10, 6))

    for name, data in results.items():

        mean = data["mean_cumulative_optimal"]
        std = data["std_cumulative_optimal"]

        margin = confidence_multiplier * std

        plt.plot(x, mean, label=name)

        plt.fill_between(
            x,
            mean - margin,
            mean + margin,
            alpha=0.15
        )

    plt.xlabel("Steps")
    plt.ylabel("Cumulative Optimal Arm Selection (%)")
    plt.title("Cumulative Optimal Selection (95% CI)")
    plt.xlim(0, steps)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


    plt.figure(figsize=(10, 6))

    for name, data in results.items():

        mean = data["mean_instantaneous_optimal"]
        std = data["std_instantaneous_optimal"]

        margin = confidence_multiplier * std

        plt.plot(x, mean * 100, label=name)

        plt.fill_between(
            x,
            (mean - margin) * 100,
            (mean + margin) * 100,
            alpha=0.15
        )

    plt.xlabel("Steps")
    plt.ylabel("Instantaneous Optimal Arm Selection (%)")
    plt.title("Instantaneous Optimal Selection (95% CI)")
    plt.xlim(0, steps)
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

        # --------------------------------
    # Graph 5: UCB Parameter Sweep
    # --------------------------------

    plt.figure(figsize=(10, 6))

    for name, data in ucb_results.items():

        mean = data["mean_regret"]
        std = data["std_regret"]

        margin = confidence_multiplier * std

        plt.plot(x, mean, label=name)

        plt.fill_between(
            x,
            mean - margin,
            mean + margin,
            alpha=0.15
        )

    plt.xlabel("Steps")
    plt.ylabel("Average Cumulative Regret")
    plt.title("UCB1: Exploration Parameter Sweep (95% CI)")
    plt.xlim(0, steps)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
