
from env import BanditEnv
from agents import ThompsonSampling
import numpy as np

env = BanditEnv(k=10, seed=42)
agent = ThompsonSampling(k=10, seed=123)

steps = 1000
optimal_picks = 0

best_arm = np.argmax(env.probs)

for step in range(steps):

    arm = agent.select_arm()
    reward = env.pull(arm)

    agent.update(arm, reward)

    if arm == best_arm:
        optimal_picks += 1

print("True probabilities:", env.probs)
print("Posterior means:",
      agent.alpha / (agent.alpha + agent.beta))

print("Alpha:", agent.alpha)
print("Beta:", agent.beta)

print("Pull counts:",
      agent.alpha + agent.beta - 2)

print("Best arm:", best_arm)
print("Optimal selections:", optimal_picks)

print("Optimal selection percentage:",
      optimal_picks / steps * 100)
