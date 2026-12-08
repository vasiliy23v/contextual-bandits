"""Офлайн-аналіз інформативності контексту (повна інформація про нагороди)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold


def ridge_oracle(R, X, lam=1.0):
    """Лінійний оракул: гребенева регресія по кожній руці на всіх користувачах."""
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d)
    Theta = np.linalg.solve(A, X.T @ R.astype(float))   # (d, K)
    pol = np.argmax(X @ Theta, axis=1)
    return pol, Theta


def cv_informativeness(R, X, n_splits=5, seed=0, C=1.0):
    n, K = R.shape
    P = np.zeros((n, K))
    kf = KFold(n_splits, shuffle=True, random_state=seed)
    for tr, te in kf.split(X):
        for a in range(K):
            y = R[tr, a]
            m = LogisticRegression(C=C, max_iter=2000)
            m.fit(X[tr, 1:], y)
            P[te, a] = m.predict_proba(X[te, 1:])[:, 1]
    pol = P.argmax(1)
    v_cv = R[np.arange(n), pol].mean()
    return dict(v_cv=v_cv, pol_cv=pol)


def summary(R, X):
    n, K = R.shape
    mu = R.mean(0)
    a_star = int(mu.argmax())
    pol_lin, _ = ridge_oracle(R, X)
    v_lin = R[np.arange(n), pol_lin].mean()
    cv = cv_informativeness(R, X)
    return dict(v_fix=mu.max(), a_star=a_star, v_perfect=(R.max(1) > 0).mean(), v_lin=v_lin, pol_lin=pol_lin,
                share_lin_not_star=(pol_lin != a_star).mean(), n_distinct_lin=len(np.unique(pol_lin)), **cv)


if __name__ == '__main__':
    import data
    for f in (data.load_movielens, data.load_lastfm):
        d = f()
        R = d['R']
        rng = np.random.default_rng(0)
        print('==', d['name'], 'V_fix', R.mean(0).max().round(4), 'V_perfect', (R.max(1) > 0).mean().round(4))
        for k, X in d['X'].items():
            s = summary(R, X)
            sp = summary(R, X[rng.permutation(len(X))])
            print(f"  {k:15s} V_cv={s['v_cv']:.4f}  V_lin={s['v_lin']:.4f}  share≠a*={s['share_lin_not_star']:.3f}"
                  f"  distinct={s['n_distinct_lin']} | perm: V_cv={sp['v_cv']:.4f} V_lin={sp['v_lin']:.4f}")
