import numpy as np

class EpsilonGreedy:
    def __init__(
        self,
        k,
        epsilon=0.1,
        decay=False,
        epsilon_min=0.01,
        alpha=None,
        seed=0
    ):
        if k <= 0:
            raise ValueError("k must be positive")

        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be between 0 and 1")

        if not 0 <= epsilon_min <= 1:
            raise ValueError("epsilon_min must be between 0 and 1")

        if alpha is not None and not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")

        self.k = k
        self.epsilon = epsilon
        self.decay = decay
        self.epsilon_min = epsilon_min
        self.alpha = alpha

        self.rng = np.random.default_rng(seed)

        self.Q = np.zeros(k)
        self.N = np.zeros(k, dtype=int)

        self.t = 0

    def select_arm(self):

        # Calculate current exploration probability
        if self.decay:
            current_epsilon = max(
                self.epsilon_min,
                1 / np.sqrt(self.t + 1)
            )
        else:
            current_epsilon = self.epsilon

        self.t += 1

        # Exploration
        if self.rng.random() < current_epsilon:
            return self.rng.integers(self.k)

        # Exploitation with random tie-breaking
        best_arms = np.flatnonzero(
            self.Q == np.max(self.Q)
        )

        return self.rng.choice(best_arms)

    def update(self, arm, reward):

        self.N[arm] += 1

        # Constant step-size update
        if self.alpha is not None:
            self.Q[arm] += self.alpha * (
                reward - self.Q[arm]
            )

        # Sample-average update
        else:
            self.Q[arm] += (
                reward - self.Q[arm]
            ) / self.N[arm]

    

class UCB1: #implementing UCB1

    def __init__(self, k, c=2, seed=None):
        self.k = k
        self.c = c
        self.rng = np.random.default_rng(seed)

        self.Q = np.zeros(k)
        self.N = np.zeros(k, dtype=int)

        self.t = 0

    def select_arm(self):

        # Step 1: Check for unplayed arms
        unplayed_arms = np.flatnonzero(self.N == 0)
        # Step 2: If unplayed arms exist, randomly select one
        if len(unplayed_arms) > 0:
            return self.rng.choice(unplayed_arms)

        # Step 3: Otherwise calculate UCB scores
        ucb_scores = self.Q + self.c * np.sqrt(
            np.log(self.t) / self.N
        )

        # Step 4: Randomly break ties and select the best arm
        best_arms = np.flatnonzero(
            ucb_scores == np.max(ucb_scores)
        )

        return self.rng.choice(best_arms)

    def update(self, arm, reward):

        # Update total time step
        self.t += 1
        # Increment arm pull count
        self.N[arm] += 1

        # Update Q using incremental average
        self.Q[arm] += (
            reward - self.Q[arm]
        ) / self.N[arm]

class ThompsonSampling:
    def __init__(self,k,seed=None):
        self.k = k
        self.rng = np.random.default_rng(seed)
        self.alpha = np.ones(k,dtype=int)
        self.beta = np.ones(k,dtype=int)

    def select_arm(self):
        # Sample from Beta distribution
        samples = self.rng.beta(
            self.alpha,
            self.beta
        )

        # Find maximum sampled value
        best_arms = np.flatnonzero(
            samples == np.max(samples)
        )

        # Randomly break ties
        return self.rng.choice(best_arms)

    def update(self, arm, reward):

        if reward == 1:
            self.alpha[arm] += 1
        else:
            self.beta[arm] += 1
class RouterEpsilonGreedy(EpsilonGreedy):

    def update(self, arm, quality, cost, lam):

        reward = quality - lam * cost

        super().update(arm, reward)

class RouterUCB1(UCB1):

    def update(self, arm, quality, cost, lam):

        reward = quality - lam * cost

        super().update(arm, reward)

class RouterThompsonSampling(ThompsonSampling):

    def __init__(self, k, costs, lam=1.0, seed=None):
        super().__init__(k, seed)

        self.costs = np.asarray(costs, dtype=float)
        self.lam = lam

    def select_arm(self):

        samples = self.rng.beta(self.alpha, self.beta)

        adjusted_samples = samples - self.lam * self.costs

        best_arms = np.flatnonzero(
            adjusted_samples == np.max(adjusted_samples)
        )

        return self.rng.choice(best_arms)