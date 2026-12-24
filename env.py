
import numpy as np

class NonStationaryBanditEnv:
    def __init__(self, k=10, seed=0, drift_std=0.01):
        self.rng = np.random.default_rng(seed)

        self.k = k
        self.drift_std = drift_std

        self.probs = self.rng.uniform(0, 1, size=k)

        self.best_prob = self.probs.max()
        self.best_arm = self.probs.argmax()

    def pull(self, arm):
        if not 0 <= arm < self.k:
            raise ValueError("Invalid arm index")

        reward = 1 if self.rng.random() < self.probs[arm] else 0

        return reward

    def step(self):
        changes = self.rng.normal(
            0,
            self.drift_std,
            size=self.k
        )

        self.probs = np.clip(
            self.probs + changes,
            0,
            1
        )

        self.best_prob = self.probs.max()
        self.best_arm = self.probs.argmax()

class BanditEnv:
    def __init__(self, k=10, seed=0, probs=None):
        self.rng = np.random.default_rng(seed)

        if probs is None:
            self.probs = self.rng.uniform(0, 1, size=k)
        else:
            self.probs = np.asarray(probs, dtype=float)

            if self.probs.ndim != 1 or len(self.probs) == 0:
                raise ValueError("probs must be a non-empty 1D array")

            if np.any((self.probs < 0) | (self.probs > 1)):
                raise ValueError("All probabilities must be between 0 and 1")

        self.k = len(self.probs)

        self.best_prob = self.probs.max()
        self.best_arm = self.probs.argmax()

    def pull(self, arm):
        if not 0 <= arm < self.k:
            raise ValueError("Invalid arm index")

        if self.rng.random() < self.probs[arm]:
            return 1
        else:
            return 0


if __name__ == "__main__":
    env = BanditEnv(k=10, seed=42)

    print("Arm Probabilities")
    print(env.probs)
    print("Number of arms:", env.k)

    n_pulls = 10_000

    rewards = [env.pull(0) for i in range(n_pulls)]
    average_reward = np.mean(rewards)

    print("\nArm 0:")
    print("True probability:", env.probs[0])
    print("Average reward:", average_reward)

    env2 = BanditEnv(k=10, seed=42)

    print("\nReproducibility test:")
    print("Probabilities identical:", np.array_equal(
        env.probs, env2.probs
    ))

    # Manual probability test
    env3 = BanditEnv(probs=[0.2, 0.5, 0.8, 0.9], seed=42)

    print("\nManual probabilities test:")
    print("Probabilities:", env3.probs)
    print("Number of arms:", env3.k)
    print("Best arm:", env3.best_arm)
    print("Best probability:", env3.best_prob)


class RouterEnv:
    def __init__(self, quality_probs=None, costs=None, lam=1.0, seed=0):

        self.rng = np.random.default_rng(seed)

        if quality_probs is None:
            quality_probs = [0.60, 0.80, 0.92]

        if costs is None:
            costs = [0.05, 0.20, 0.50]

        self.quality_probs = np.asarray(quality_probs, dtype=float)
        self.costs = np.asarray(costs, dtype=float)
        self.lam = lam

        if self.quality_probs.ndim != 1 or len(self.quality_probs) == 0:
            raise ValueError("quality_probs must be a non-empty 1D array")

        if self.costs.ndim != 1 or len(self.costs) != len(self.quality_probs):
            raise ValueError("costs must match quality_probs")

        if np.any((self.quality_probs < 0) | (self.quality_probs > 1)):
            raise ValueError("Quality probabilities must be between 0 and 1")

        if np.any(self.costs < 0):
            raise ValueError("Costs cannot be negative")

        if lam < 0:
            raise ValueError("Lambda cannot be negative")

        self.k = len(self.quality_probs)

        self.expected_rewards = (
            self.quality_probs - self.lam * self.costs
        )

        self.best_arm = np.argmax(self.expected_rewards)
        self.best_reward = np.max(self.expected_rewards)

    def pull(self, arm):

        if not 0 <= arm < self.k:
            raise ValueError("Invalid arm index")

        quality = int(
            self.rng.random() < self.quality_probs[arm]
        )

        return quality

