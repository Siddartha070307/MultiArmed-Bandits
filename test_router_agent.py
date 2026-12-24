from agents import RouterEpsilonGreedy

agent = RouterEpsilonGreedy(
    k=3,
    epsilon=0,
    alpha=1.0,
    seed=42
)

# Medium model: quality=1, cost=0.20, lambda=2
agent.update(
    arm=1,
    quality=1,
    cost=0.20,
    lam=2
)

print("Q values:", agent.Q)
print("Arm counts:", agent.N)