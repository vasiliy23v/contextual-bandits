"""Перевірка коректності реалізації алгоритмів і відтворюваності результатів."""
import json
import numpy as np
import bandits as B
import data
from run import T


def test_linucb_sherman_morrison(seed=0):
    rng = np.random.default_rng(seed)
    K, d, lam = 3, 5, 1.0
    ag = B.LinUCB(K, d, alpha=0.7, lam=lam)
    V = np.tile(lam * np.eye(d), (K, 1, 1))
    b = np.zeros((K, d))
    for _ in range(500):
        x = rng.normal(size=d)
        a = ag.select(x, rng)
        r = int(rng.random() < 0.3)
        ag.update(a, r, x)
        V[a] += np.outer(x, x)
        b[a] += r * x
    for a in range(K):
        assert np.allclose(ag.Vinv[a], np.linalg.inv(V[a]), atol=1e-8)
        assert np.allclose(ag.theta[a], np.linalg.solve(V[a], b[a]), atol=1e-8)
    # правило вибору
    x = rng.normal(size=d)
    score = [ag.theta[a] @ x + 0.7 * np.sqrt(x @ np.linalg.solve(V[a], x)) for a in range(K)]
    assert ag.select(x, rng) == int(np.argmax(score))
    return 'LinUCB: обернені матриці та оцінки θ збігаються з прямим обчисленням; правило вибору відповідає (3.6)'


def test_linucb_reduces_to_counts(seed=1):
    """При x ≡ 1 (d = 1) оцінка θ_a = S_a / (λ + N_a), бонус = α / sqrt(λ + N_a)."""
    rng = np.random.default_rng(seed)
    ag = B.LinUCB(2, 1, alpha=1.0, lam=1.0)
    N, S = np.zeros(2), np.zeros(2)
    x = np.ones(1)
    for _ in range(200):
        a = ag.select(x, rng)
        r = int(rng.random() < [0.3, 0.6][a])
        ag.update(a, r, x)
        N[a] += 1
        S[a] += r
    assert np.allclose(ag.theta[:, 0], S / (1 + N))
    assert np.allclose(np.sqrt(ag.Vinv[:, 0, 0]), 1 / np.sqrt(1 + N))
    return 'LinUCB при d = 1: θ̂_a = S_a/(λ+N_a), ширина = 1/√(λ+N_a) (зв\'язок з UCB1, п. 3.5)'


def test_ucb1_index(seed=2):
    rng = np.random.default_rng(seed)
    ag = B.UCB1(3, c=0.5)
    for t in range(1, 101):
        a = ag.select(None, rng)
        if t > 3:
            idx = ag.s / ag.n + 0.5 * np.sqrt(np.log(t) / ag.n)
            assert a in np.flatnonzero(idx == idx.max())
        else:
            assert ag.n[a] == 0
        ag.update(a, int(rng.random() < 0.5), None)
    assert ag.n.sum() == 100
    return 'UCB1: кожна рука обирається раз на початку, далі — максимум індексу (2.3)'


def test_thompson_counts(seed=3):
    rng = np.random.default_rng(seed)
    ag = B.ThompsonSampling(4)
    S, F = np.zeros(4), np.zeros(4)
    for _ in range(300):
        a = ag.select(None, rng)
        r = int(rng.random() < 0.4)
        ag.update(a, r, None)
        S[a] += r
        F[a] += 1 - r
    assert np.allclose(ag.al, 1 + S) and np.allclose(ag.be, 1 + F)
    return 'Thompson Sampling: апостеріорні параметри Beta(1+S_a, 1+F_a) (лема 4.1)'


def test_bernoulli_sanity():
    """Двоверстатний бандит μ = (0.5, 0.6): частка оптимальної руки має зростати."""
    mu = np.array([0.5, 0.6])
    res = {}
    for name, ag_cls, kw in (('UCB1', B.UCB1, {}), ('TS', B.ThompsonSampling, {}), ('eps', B.EpsilonGreedy, {'eps': 0.1})):
        shares = []
        for seed in range(20):
            rng = np.random.default_rng(seed)
            ag = ag_cls(2, **kw)
            arms = []
            for t in range(5000):
                a = ag.select(None, rng)
                ag.update(a, int(rng.random() < mu[a]), None)
                arms.append(a)
            shares.append(np.mean(np.array(arms[-1000:]) == 1))
        res[name] = float(np.mean(shares))
        assert res[name] > 0.7, (name, res[name])
    return 'Двоверстатний бандит: частка оптимальної руки на кроках 4001–5000 — ' + ', '.join(f'{k} {v:.2f}' for k, v in res.items())


def test_proposition_5_1():
    """Для неконтекстних політик E[G_T] = −E[R̄_T]: перевірка на збережених результатах."""
    z = np.load('main.npz')
    d = data.load_movielens()
    R = d['R']
    mu = R.mean(0)
    a_star = int(mu.argmax())
    out = []
    for k in ('ml|-|Thompson Sampling||', 'ml|-|UCB1|c=0.25|', 'ml|-|ε-Greedy|eps=0.05|'):
        rew, arms, seeds = z[k + '#rew'].astype(float), z[k + '#arms'].astype(int), z[k + '#seeds']
        U = np.stack([B.user_sequence(len(R), T, s) for s in seeds])
        G = (rew - R[U, a_star]).sum(1)
        P = (mu[a_star] - mu[arms]).sum(1)
        diff = G + P
        h = 2.01 * diff.std(ddof=1) / np.sqrt(len(diff))
        assert abs(diff.mean()) < h, (k, diff.mean(), h)
        out.append(f'{k.split("|")[2]}: {diff.mean():+.1f} ± {h:.1f}')
    return 'Твердження 5.1: середнє G_T + R̄_T не відрізняється від нуля (' + '; '.join(out) + ')'


def test_reproducibility():
    z = np.load('main.npz')
    best = json.load(open('best_params.json', encoding='utf-8'))
    D = {'ml': data.load_movielens(), 'lfm': data.load_lastfm()}
    checks = [('ml', 'Поведінковий', 'LinUCB', {'alpha': best['ml']['LinUCB|Поведінковий']['alpha']}, 'ml|Поведінковий|LinUCB|alpha=1|'),
              ('lfm', 'Теговий', 'LinUCB', {'alpha': 0.5}, 'lfm|Теговий|LinUCB|alpha=0.5|'),
              ('ml', None, 'Thompson Sampling', {}, 'ml|-|Thompson Sampling||'),
              ('lfm', None, 'UCB1', {'c': 0.25}, 'lfm|-|UCB1|c=0.25|')]
    for dom, ctx, algo, p, key in checks:
        X = D[dom]['X'][ctx] if ctx else next(iter(D[dom]['X'].values()))
        for s in (0, 17, 49):
            arms, rew = B.simulate(D[dom]['R'], X, algo, p, T, s)
            j = list(z[key + '#seeds']).index(s)
            assert np.array_equal(arms, z[key + '#arms'][j]) and np.array_equal(rew, z[key + '#rew'][j]), (key, s)
    return 'Відтворюваність: повторний запуск дає побітово ті самі послідовності для 12 перевірених прогонів'


if __name__ == '__main__':
    for f in (test_linucb_sherman_morrison, test_linucb_reduces_to_counts, test_ucb1_index, test_thompson_counts,
              test_bernoulli_sanity, test_proposition_5_1, test_reproducibility):
        print('OK ', f())
