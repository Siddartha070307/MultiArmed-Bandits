import numpy as np

class BanditEnv:
    def __init__(self, k=10, seed=0):
        self.rng = np.random.default_rng(seed)
        self.probs = self.rng.uniform(0,1,size=k)
        self.best_prob = self.probs.max()
        self.best_arm = self.probs.argmax()

    def pull(self, arm):
        if self.rng.random() < self.probs[arm]:
            return 1
        else:
            return 0
if __name__ == "__main__":
    env = BanditEnv(k=10,seed=42)#create env and print probs
    print("Arm Probabilites")
    print(env.probs)

    n_pulls = 10_000#Pull arm 0 10,000 times

    rewards = [env.pull(0) for i in range(n_pulls)]

    average_reward = np.mean(rewards)

    print("\nArm 0:")
    print("True probability:", env.probs[0])
    print("Average reward:", average_reward)

    env2 = BanditEnv(k=10, seed=42)#check reproducability

    print("\nReproducibility test:")
    print("Probabilities identical:", np.array_equal(
        env.probs, env2.probs
    ))