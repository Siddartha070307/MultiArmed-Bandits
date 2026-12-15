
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

    # Store results from every experiment
    all_regrets = []
    all_optimal_picks = []

    for seed in range(seeds):

        # Create a fresh environment
        env = BanditEnv(
            **env_kwargs,
            seed=seed
        )

        # Create a fresh agent
        agent = agent_class(
            k=env_kwargs["k"],
            **agent_kwargs,
            seed=seed + 10000
        )

        # Find the true best arm
        best_arm = np.argmax(env.probs)
        best_prob = env.probs[best_arm]

        # Store results for this experiment
        regrets = np.zeros(steps)
        optimal_picks = np.zeros(steps)

        cumulative_regret = 0
        optimal_count = 0

        for t in range(steps):

            # Agent selects an arm
            arm = agent.select_arm()

            # Environment returns reward
            reward = env.pull(arm)

            # Agent learns
            agent.update(arm, reward)

            # Calculate instantaneous regret
            regret = best_prob - env.probs[arm]
            cumulative_regret += regret

            if arm == best_arm:
                optimal_count += 1

            # Record cumulative regret
            regrets[t] = cumulative_regret

            # Record optimal selection percentage
            optimal_picks[t] = (
                optimal_count / (t + 1)
            ) * 100

        all_regrets.append(regrets)
        all_optimal_picks.append(optimal_picks)

    # Average across all experiments
    mean_regret = np.mean(all_regrets, axis=0)

    mean_optimal_picks = np.mean(
        all_optimal_picks,
        axis=0
    )

    return mean_regret, mean_optimal_picks


if __name__ == "__main__":

    env_kwargs = {"k": 10}
    steps = 10000
    seeds = 200

    algorithms = {
        "Epsilon-Greedy": (
            EpsilonGreedy,
            {"epsilon": 0.1}
        ),

        "UCB1": (
            UCB1,
            {"c": 2}
        ),

        "Thompson Sampling": (
            ThompsonSampling,
            {}
        )
    }

    results = {}

    for name, (agent_class, agent_kwargs) in algorithms.items():

        print(f"Running {name}...")

        regret, optimal = run_experiment(
            agent_class,
            env_kwargs,
            agent_kwargs,
            steps,
            seeds
        )

        results[name] = {
            "regret": regret,
            "optimal": optimal
        }

        print("Final cumulative regret:", regret[-1])
        print(
            "Final optimal selection percentage:",
            optimal[-1]
        )
        print("-" * 40)

    # X-axis: Number of steps
    x = np.arange(1, steps + 1)

    plt.figure(figsize=(10, 6))  #cummulative regret graph

    for name, data in results.items():
        plt.plot(
            x,
            data["regret"],
            label=name
        )

    plt.xlabel("Steps")
    plt.ylabel("Average Cumulative Regret")
    plt.title("Cumulative Regret Comparison")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.show()

    plt.figure(figsize=(10, 6)) #Optimal arm graph

    for name, data in results.items():
        plt.plot(
            x,
            data["optimal"],
            label=name
        )

    plt.xlabel("Steps")
    plt.ylabel("Optimal Arm Selection (%)")
    plt.title("Optimal Arm Selection Comparison")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.show()
