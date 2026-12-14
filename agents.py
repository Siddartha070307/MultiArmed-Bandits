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