from agents import RouterUCB1

agent = RouterUCB1(
    k=3,
    c=1,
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
print("Total steps:", agent.t)

