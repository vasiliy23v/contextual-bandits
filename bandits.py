"""Реалізація алгоритмів багаторукого бандита та процедури симуляції."""
import numpy as np


class Random:
    name = 'Random'
    contextual = False

    def __init__(self, K, d=None):
        self.K = K

    def select(self, x, rng):
        return int(rng.integers(self.K))

    def update(self, a, r, x):
        pass


class EpsilonGreedy:
    name = 'ε-Greedy'
    contextual = False

    def __init__(self, K, d=None, eps=0.1):
        self.K, self.eps = K, eps
        self.n = np.zeros(K)
        self.s = np.zeros(K)

    def select(self, x, rng):
        untried = np.flatnonzero(self.n == 0)
        if untried.size:
            return int(rng.choice(untried))
        if rng.random() < self.eps:
            return int(rng.integers(self.K))
        m = self.s / self.n
        return int(rng.choice(np.flatnonzero(m == m.max())))

    def update(self, a, r, x):
        self.n[a] += 1
        self.s[a] += r


class UCB1:
    name = 'UCB1'
    contextual = False

    def __init__(self, K, d=None, c=np.sqrt(2)):
        self.K, self.c = K, c
        self.n = np.zeros(K)
        self.s = np.zeros(K)
        self.t = 0

    def select(self, x, rng):
        self.t += 1
        untried = np.flatnonzero(self.n == 0)
        if untried.size:
            return int(rng.choice(untried))
        u = self.s / self.n + self.c * np.sqrt(np.log(self.t) / self.n)
        return int(rng.choice(np.flatnonzero(u == u.max())))

    def update(self, a, r, x):
        self.n[a] += 1
        self.s[a] += r


class ThompsonSampling:
    name = 'Thompson Sampling'
    contextual = False

    def __init__(self, K, d=None, a0=1.0, b0=1.0):
        self.al = np.full(K, a0)
        self.be = np.full(K, b0)

    def select(self, x, rng):
        return int(np.argmax(rng.beta(self.al, self.be)))

    def update(self, a, r, x):
        self.al[a] += r
        self.be[a] += 1 - r


class LinUCB:
    """Disjoint LinUCB (Li et al., 2010): окрема гребенева регресія для кожної руки."""
    name = 'LinUCB'
    contextual = True

    def __init__(self, K, d, alpha=1.0, lam=1.0):
        self.alpha = alpha
        self.Vinv = np.tile(np.eye(d) / lam, (K, 1, 1))
        self.b = np.zeros((K, d))
        self.theta = np.zeros((K, d))

    def select(self, x, rng):
        Vx = self.Vinv @ x                      # (K, d)
        width = np.sqrt(np.maximum(Vx @ x, 0))  # (K,)
        p = self.theta @ x + self.alpha * width
        return int(rng.choice(np.flatnonzero(p >= p.max() - 1e-12)))

    def update(self, a, r, x):
        Vi = self.Vinv[a]
        Vx = Vi @ x
        Vi -= np.outer(Vx, Vx) / (1.0 + x @ Vx)   # формула Шермана–Моррісона
        self.b[a] += r * x
        self.theta[a] = Vi @ self.b[a]


ALGOS = {'Random': Random, 'ε-Greedy': EpsilonGreedy, 'UCB1': UCB1,
         'Thompson Sampling': ThompsonSampling, 'LinUCB': LinUCB}


def user_sequence(n_users, T, seed):
    return np.random.default_rng(seed).integers(n_users, size=T)


def simulate(R, X, algo, params, T, seed, perm=None):
    """Один прогін: користувачі надходять рівноймовірно з поверненням.
    R — матриця нагород (n_users × K), X — контексти (n_users × d).
    perm — перестановка контекстів (негативний контроль)."""
    n, K = R.shape
    d = X.shape[1]
    us = user_sequence(n, T, seed)
    rng = np.random.default_rng(seed + 1_000_003)
    Xs = X if perm is None else X[perm]
    agent = ALGOS[algo](K, d, **params)
    arms = np.empty(T, dtype=np.int8)
    rew = np.empty(T, dtype=np.int8)
    for t in range(T):
        u = us[t]
        x = Xs[u]
        a = agent.select(x, rng)
        r = int(R[u, a])
        agent.update(a, r, x)
        arms[t] = a
        rew[t] = r
    return arms, rew
