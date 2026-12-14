from env import BanditEnv
from agents import UCB1
import numpy as np

env = BanditEnv(k=10, seed=42)
agent = UCB1(k=10, c=2, seed=123)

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
print("Learned estimates:", agent.Q)
print("Pull counts:", agent.N)

print("Best arm:", best_arm)
print("Most selected arm:", np.argmax(agent.N))

print("Optimal arm selections:", optimal_picks)

print("Optimal selection percentage:",
      optimal_picks / steps * 100)

print("Total interactions:", agent.t)
