from env import BanditEnv
from agents import EpsilonGreedy
import numpy as np

# 1. Create environment
env = BanditEnv(k=10, seed=42)

# 2. Create agent
agent = EpsilonGreedy(k=10, epsilon=0.1, seed=123)

# 3. Run for 1000 steps
steps = 1000
optimal_picks = 0

best_arm = np.argmax(env.probs)

for step in range(steps):
    # Agent selects an arm
    arm = agent.select_arm()
    # Environment gives reward
    reward = env.pull(arm)

    # Agent learns from reward
    agent.update(arm, reward)
    # Check whether best arm was selected
    if arm == best_arm:
        optimal_picks += 1


print("True probabilities:", env.probs)
print("Learned estimates:", agent.Q)
print("Pull counts:", agent.N)

print("Best arm:", best_arm)
print("Most selected arm:", np.argmax(agent.N))

print("Optimal arm selections:",
      optimal_picks)

print("Optimal selection percentage:",
      optimal_picks / steps * 100)
decay_agent = EpsilonGreedy(
    k=10,
    decay=True,
    epsilon_min=0.01,
    seed=42
)

print("\nEpsilon decay test:")

for t in [0, 3, 24, 99, 399, 2499, 4999, 9999]:
    epsilon = max(
        decay_agent.epsilon_min,
        1 / np.sqrt(t + 1)
    )
    print(f"Step {t+1}: epsilon = {epsilon:.4f}")

# Constant alpha test
alpha_agent = EpsilonGreedy(
    k=2,
    epsilon=0.1,
    alpha=0.1,
    seed=42
)

alpha_agent.update(0, 1)
alpha_agent.update(0, 0)

print("\nConstant alpha test:")
print("Q values:", alpha_agent.Q)
