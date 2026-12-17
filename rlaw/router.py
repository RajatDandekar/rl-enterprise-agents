"""Project 2: a contextual bandit that learns which model to call.

Arms are frozen models (or "accept the 4B answer" vs "escalate to the 235B"). The
bandit sees a context vector, picks an arm, and observes ONLY that arm's reward:
    reward = 1[answer correct] - lambda * cost / C
where cost = active parameters (billions) x tokens processed, and C is the mean
cost of one 235B call on the pool. Sweeping lambda traces a cost/accuracy frontier.

Protocol: learn online over the POOL stream (shuffled, several seeds), freeze,
evaluate greedily on the held-out TEST questions.
"""
from __future__ import annotations

import numpy as np


class LinUCB:
    """Disjoint LinUCB (Li et al., 2010) with Sherman-Morrison inverse updates."""

    def __init__(self, n_arms: int, d: int, alpha: float = 0.5, l2: float = 1.0):
        self.alpha = alpha
        self.Ainv = np.stack([np.eye(d) / l2 for _ in range(n_arms)])
        self.b = np.zeros((n_arms, d))

    def means(self, x):
        return np.einsum("kij,kj,i->k", self.Ainv, self.b, x)

    def choose(self, x, explore: bool = True) -> int:
        m = self.means(x)
        if explore:
            m = m + self.alpha * np.sqrt(np.einsum("i,kij,j->k", x, self.Ainv, x))
        return int(np.argmax(m))

    def update(self, arm: int, x, r: float):
        Ax = self.Ainv[arm] @ x
        self.Ainv[arm] -= np.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b[arm] += r * x


def run_bandit(X_pool, R_pool, X_test, seed: int, alpha: float = 0.5):
    """Online over a shuffled pool stream, then frozen greedy choices on test.

    R_pool: (n, k) rewards of every arm; the bandit only reads R[i, chosen].
    Returns (test arm choices, online rewards collected on the pool stream).
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X_pool))
    bandit = LinUCB(R_pool.shape[1], X_pool.shape[1], alpha=alpha)
    online = []
    for i in order:
        a = bandit.choose(X_pool[i])
        bandit.update(a, X_pool[i], R_pool[i, a])
        online.append(R_pool[i, a])
    test_choices = np.array([bandit.choose(x, explore=False) for x in X_test])
    return test_choices, np.array(online)


def full_info_policy(X_pool, R_pool, X_test, l2: float = 1.0):
    """Reference that cheats on feedback: ridge regression per arm with EVERY arm's reward seen."""
    d = X_pool.shape[1]
    W = [np.linalg.solve(X_pool.T @ X_pool + l2 * np.eye(d), X_pool.T @ R_pool[:, k]) for k in range(R_pool.shape[1])]
    return np.argmax(np.stack([X_test @ w for w in W], 1), 1)
