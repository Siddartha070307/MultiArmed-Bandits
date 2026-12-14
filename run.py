import numpy as np

class BanditEnv:
    def __init__(self, k=10, seed=0):
        self.rng = np.random.default_rng(seed)
        self.probs = self.rng.uniform(0,1,size=k)
        self.best_prob = self.probs.max()
        self.best_arm = self.probs.argmax()

    def pull(self, arm):
        if self.rng.random < self.probs[arm]:
            return 1
        else:
            return 0