from agents import RouterThompsonSampling

agent = RouterThompsonSampling(
    k=3,
    costs=[0.05, 0.20, 0.50],
    lam=2,
    seed=42
)

print("Selected arm:", agent.select_arm())

# Medium model: observed quality = 1
agent.update(arm=1, reward=1)

print("Alpha:", agent.alpha)
print("Beta:", agent.beta)