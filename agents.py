import numpy as np
class EpsilonGreedy:
    def __init__(self, k, epsilon, seed=0):
        self.k = k
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros(k)
        self.N = np.zeros(k,dtype=int)
        # self.k, self.epsilon, self.rng, self.Q, self.N

    def select_arm(self):
        if self.rng.random()<self.epsilon:
            return self.rng.integers(self.k)
        best_arms = np.flatnonzero(self.Q == np.max(self.Q))
        return self.rng.choice(best_arms)
        # with probability epsilon: random arm
        # else: best Q, ties broken randomly

    def update(self, arm, reward):
        self.N[arm]+=1
        self.Q[arm]+=(reward-self.Q[arm])/self.N[arm]
        # N[arm] += 1
        # Q[arm] += (reward - Q[arm]) / N[arm] ---> update arm
    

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
