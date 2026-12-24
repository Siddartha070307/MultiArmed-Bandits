from env import RouterEnv

env = RouterEnv(lam=1.0, seed=42)

print("Expected rewards:", env.expected_rewards)
print("Best arm:", env.best_arm)
print("Best expected reward:", env.best_reward)

print("Observed quality:", env.pull(0))