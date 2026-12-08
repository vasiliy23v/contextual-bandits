"""Запуск налаштування гіперпараметрів та основного експерименту."""
import itertools, json, sys, time
import numpy as np
from multiprocessing import Pool
import data, bandits as B

T = 10_000
TUNE_SEEDS = list(range(1000, 1010))
EVAL_SEEDS = list(range(50))
GRIDS = {'ε-Greedy': ('eps', [0.01, 0.02, 0.05, 0.1, 0.2]),
         'UCB1': ('c', [0.05, 0.1, 0.25, 0.5, 1.0, float(np.sqrt(2))]),
         'LinUCB': ('alpha', [0.05, 0.1, 0.25, 0.5, 1.0, 2.0])}
DEFAULTS = {'ε-Greedy': {'eps': 0.1}, 'UCB1': {'c': float(np.sqrt(2))}, 'LinUCB': {'alpha': 1.0}}

DS = {}


def get(dom):
    if dom not in DS:
        DS[dom] = data.load_movielens() if dom == 'ml' else data.load_lastfm()
    return DS[dom]


def job(args):
    dom, ctx, algo, params, seed, perm = args
    d = get(dom)
    X = d['X'][ctx] if ctx else next(iter(d['X'].values()))
    p = np.random.default_rng(seed + 777).permutation(len(X)) if perm else None
    arms, rew = B.simulate(d['R'], X, algo, params, T, seed, perm=p)
    return args, arms, rew


def key(dom, ctx, algo, params, perm):
    ps = ','.join(f'{k}={v:.4g}' for k, v in params.items())
    return f'{dom}|{ctx or "-"}|{algo}|{ps}|{"perm" if perm else ""}'


def run(jobs, out):
    t0 = time.time()
    res = {}
    with Pool(2) as pool:
        for i, (args, arms, rew) in enumerate(pool.imap_unordered(job, jobs, chunksize=4)):
            dom, ctx, algo, params, seed, perm = args
            res.setdefault(key(dom, ctx, algo, params, perm), {})[seed] = (arms, rew)
            if i % 100 == 0:
                print(i, len(jobs), round(time.time() - t0), flush=True)
    store = {}
    for k, v in res.items():
        seeds = sorted(v)
        store[k + '#arms'] = np.stack([v[s][0] for s in seeds])
        store[k + '#rew'] = np.stack([v[s][1] for s in seeds])
        store[k + '#seeds'] = np.array(seeds)
    np.savez_compressed(out, **store)
    print('saved', out, len(res), 'configs', round(time.time() - t0), 's')


CTX = {'ml': ['Демографічний', 'Поведінковий'], 'lfm': ['Теговий', 'Поведінковий']}

if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'tune':
        jobs = []
        for dom in ('ml', 'lfm'):
            for algo, (pn, grid) in GRIDS.items():
                ctxs = CTX[dom] if algo == 'LinUCB' else [None]
                for ctx, v, s in itertools.product(ctxs, grid, TUNE_SEEDS):
                    jobs.append((dom, ctx, algo, {pn: v}, s, False))
            for s in TUNE_SEEDS:
                jobs.append((dom, None, 'Thompson Sampling', {}, s, False))
        run(jobs, 'tune.npz')
    elif stage == 'best':
        z = np.load('tune.npz')
        best = {}
        for k in z.files:
            if not k.endswith('#rew'):
                continue
            dom, ctx, algo, ps, _ = k[:-len('#rew')].split('|')
            if algo not in GRIDS:
                continue
            pn, grid = GRIDS[algo]
            v = next(g for g in grid if f'{pn}={g:.4g}' == ps)
            name = f'LinUCB|{ctx}' if algo == 'LinUCB' else algo
            m = float(z[k].mean())
            if name not in best.setdefault(dom, {}) or m > best[dom][name][1]:
                best[dom][name] = ({pn: v}, m)
        best = {dom: {name: p for name, (p, m) in b.items()} for dom, b in best.items()}
        json.dump(best, open('best_params.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print(best)
    elif stage == 'main':
        best = json.load(open('best_params.json', encoding='utf-8'))
        jobs = []
        for dom in ('ml', 'lfm'):
            nonctx = [('Random', {}), ('ε-Greedy', DEFAULTS['ε-Greedy']), ('ε-Greedy', best[dom]['ε-Greedy']),
                      ('UCB1', DEFAULTS['UCB1']), ('UCB1', best[dom]['UCB1']), ('Thompson Sampling', {})]
            seen = set()
            for algo, p in nonctx:
                k = (algo, tuple(p.items()))
                if k in seen:
                    continue
                seen.add(k)
                jobs += [(dom, None, algo, p, s, False) for s in EVAL_SEEDS]
            for ctx in CTX[dom]:
                pb = best[dom]['LinUCB|' + ctx]
                plist = [DEFAULTS['LinUCB']] + ([pb] if pb != DEFAULTS['LinUCB'] else [])
                for p in plist:
                    jobs += [(dom, ctx, 'LinUCB', p, s, False) for s in EVAL_SEEDS]
                jobs += [(dom, ctx, 'LinUCB', pb, s, True) for s in EVAL_SEEDS]
        run(jobs, 'main.npz')
