"""Побудова рисунків за результатами run.py (main.npz, tune.npz, best_params.json).

python plots.py thesis  — рисунки 5.4, 5.5, 5.7, 6.2, 6.3 і 6.8 роботи (пастельні кольори)
python plots.py groups  — характеристики жанрових сегментів Last.fm, наведені в п. 6.2.3 і 6.5.1
python plots.py slides  — рисунки презентації (кольорові; з аргументом gray — у відтінках сірого)
"""
import json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy import stats
import data, offline, bandits as B

T = 10_000
CTX = {'ml': ['Демографічний', 'Поведінковий'], 'lfm': ['Теговий', 'Поведінковий']}

# Кожен алгоритм має власний тип лінії, тож рисунки читаються і без кольору.
PASTEL = {'rand': '#BDBDBD', 'eps': '#F6B26B', 'ucb': '#B4A7D6', 'ts': '#93C47D', 'lin1': '#9FC5E8', 'lin2': '#E06666'}
GRAY = {'rand': '#C8C8C8', 'eps': '#A0A0A0', 'ucb': '#808080', 'ts': '#555555', 'lin1': '#9A9A9A', 'lin2': '#000000'}
LS = {'rand': ':', 'eps': '-.', 'ucb': '--', 'ts': (0, (1, 1.5)), 'lin1': '-', 'lin2': '-'}
NAMES = {
    'thesis': {'rand': 'Random', 'eps': 'ε-Greedy', 'ucb': 'UCB1', 'ts': 'Thompson Sampling',
               'lin1': {'ml': 'LinUCB (демографічний)', 'lfm': 'LinUCB (теговий)'}, 'lin2': 'LinUCB (поведінковий)'},
    'slides': {'rand': 'випадковий вибір', 'eps': 'ε-жадібний', 'ucb': 'UCB1', 'ts': 'вибірка Томпсона',
               'lin1': {'ml': 'LinUCB, демографічні ознаки', 'lfm': 'LinUCB, тегові ознаки'}, 'lin2': 'LinUCB, поведінкові ознаки'}}
TITLE = {'ml': 'Фільми (MovieLens 100K)', 'lfm': 'Музика (Last.fm HetRec 2011)'}


def setup(mode):
    base = {'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
            'legend.frameon': False, 'savefig.dpi': 220, 'savefig.bbox': 'tight', 'lines.linewidth': 1.8}
    if mode == 'thesis':
        base.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': 11})
    else:
        base.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'font.size': 16, 'axes.linewidth': 1.0})
    plt.rcParams.update(base)


def key(dom, ctx, algo, params, perm=False):
    ps = ','.join(f'{k}={v:.4g}' for k, v in params.items())
    return f'{dom}|{ctx or "-"}|{algo}|{ps}|{"perm" if perm else ""}'


class Results:
    def __init__(self, main='main.npz', best='best_params.json'):
        self.z = np.load(main)
        self.best = json.load(open(best, encoding='utf-8'))
        self.ds = {'ml': data.load_movielens(), 'lfm': data.load_lastfm()}

    def rew(self, dom, ctx, algo, params, perm=False):
        return self.z[key(dom, ctx, algo, params, perm) + '#rew'].astype(float)

    def tuned(self, dom):
        """Налаштовані конфігурації: код алгоритму -> (ctx, algo, params)."""
        b = self.best[dom]
        c1, c2 = CTX[dom]
        return {'rand': (None, 'Random', {}), 'eps': (None, 'ε-Greedy', b['ε-Greedy']),
                'ucb': (None, 'UCB1', b['UCB1']), 'ts': (None, 'Thompson Sampling', {}),
                'lin1': (c1, 'LinUCB', b['LinUCB|' + c1]), 'lin2': (c2, 'LinUCB', b['LinUCB|' + c2])}

    def mu_star(self, dom):
        return self.ds[dom]['R'].mean(0).max()


def name(mode, a, dom):
    n = NAMES[mode][a]
    return n[dom] if isinstance(n, dict) else n


def ci(x, axis=0):
    """Півширина 95% довірчого інтервалу на основі t-розподілу."""
    n = x.shape[axis]
    return stats.t.ppf(0.975, n - 1) * x.std(axis=axis, ddof=1) / np.sqrt(n)


# ---------- окремі графіки ----------
def learning(res, dom, ax, mode, algos, col, block=500):
    t = np.arange(block, T + 1, block) - block / 2
    for a in algos:
        r = res.rew(dom, *res.tuned(dom)[a])
        m = r.reshape(len(r), -1, block).mean(2).mean(0)
        lw = 1.8 if mode == 'thesis' else 2.6
        ax.plot(t, m, color=col[a], ls=LS[a], lw=lw + 0.8 if a == 'lin2' else lw, label=name(mode, a, dom))
    ax.axhline(res.mu_star(dom), color='k', ls='--', lw=0.9)
    ax.annotate('μ*', (T, res.mu_star(dom)), xytext=(4, 0), textcoords='offset points', va='center')
    ax.set_xlim(0, T)
    ax.set_xlabel('крок t')


def gain(res, dom, ax, mode, algos, col):
    R = res.ds[dom]['R']
    a_star = R.mean(0).argmax()
    U = np.stack([B.user_sequence(len(R), T, s) for s in range(50)])
    for a in algos:
        r = res.rew(dom, *res.tuned(dom)[a])
        G = np.cumsum(r - R[U, a_star], axis=1).mean(0)
        ax.plot(np.arange(1, T + 1), G, color=col[a], ls=LS[a], lw=2.6 if a == 'lin2' else 1.8, label=name(mode, a, dom))
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlim(0, T)
    ax.set_ylim(-1200, None)
    ax.set_xlabel('крок t')
    ax.set_ylabel('накопичений виграш $G_t$')


def sensitivity(tune, res, dom, axes, col):
    z = np.load(tune)
    def curve(ctx, algo, pn, grid):
        m, h = [], []
        for v in grid:
            c = z[key(dom, ctx, algo, {pn: v}) + '#rew'].mean(1)
            m.append(c.mean()); h.append(ci(c))
        return np.array(m), np.array(h)
    ts = z[key(dom, None, 'Thompson Sampling', {}) + '#rew'].mean(1).mean()
    panels = [('ε-Greedy', 'eps', [0.01, 0.02, 0.05, 0.1, 0.2], [(None, 'eps')], 'ε'),
              ('UCB1', 'c', [0.05, 0.1, 0.25, 0.5, 1.0, float(np.sqrt(2))], [(None, 'ucb')], 'c'),
              ('LinUCB', 'alpha', [0.05, 0.1, 0.25, 0.5, 1.0, 2.0], [(CTX[dom][0], 'lin1'), (CTX[dom][1], 'lin2')], 'α')]
    for ax, (algo, pn, grid, series, xl), letter in zip(axes, panels, 'абв'):
        for ctx, a in series:
            m, h = curve(ctx, algo, pn, grid)
            lab = None if ctx is None else ('демографічний контекст' if a == 'lin1' and dom == 'ml' else
                                            'теговий контекст' if a == 'lin1' else 'поведінковий контекст')
            ax.errorbar(grid, m, yerr=h, color=col[a], ls=LS[a] if a != 'lin2' else '-', marker='o', ms=4,
                        lw=1.6, elinewidth=0.9, capsize=0, label=lab)
        ax.axhline(res.mu_star(dom), color='k', ls='--', lw=0.9)
        ax.axhline(ts, color='0.45', ls=':', lw=1.2)
        ax.set_xscale('log')
        ax.set_xlabel(xl)
        ax.set_title(f'{letter}) {algo}', loc='left', fontsize=11)
    axes[0].set_ylabel('середня нагорода')
    axes[2].legend(loc='upper left', fontsize=8.5)


GENRE_TAGS = {
    'Поп': ['pop', 'dance', 'dance pop', 'teen pop', 'pop rock'],
    'Хіп-хоп і R&B': ['hip-hop', 'hip hop', 'rap', 'rnb', 'r&b', 'soul'],
    'Рок': ['rock', 'classic rock', 'alternative rock', 'alternative', 'hard rock', 'grunge', 'punk', 'punk rock',
            'progressive rock', 'post-punk', 'new wave', '80s', 'british'],
    'Інді': ['indie', 'indie rock', 'indie pop'],
    'Електроніка': ['electronic', 'electronica', 'techno', 'trance', 'house', 'ambient', 'idm', 'electro', 'synthpop',
                    'industrial'],
    'Метал': ['metal', 'heavy metal', 'death metal', 'black metal', 'thrash metal', 'power metal', 'metalcore',
              'nu metal', 'doom metal', 'progressive metal', 'symphonic metal', 'gothic metal', 'melodic death metal']}
GENRES = list(GENRE_TAGS)
NO_GENRE = 'без жанру'


def popularity(d, dom):
    """Кількість оцінок фільму (MovieLens) або кількість слухачів виконавця (Last.fm) за спаданням."""
    c = d['ratings'].groupby('i').size() if dom == 'ml' else d['ua'].groupby('a').u.nunique()
    return np.sort(c.values)[::-1]


def genre_groups(d):
    """Жанр користувача Last.fm — жанр, на який припадає найбільша частка його прослуховувань виконавців
    поза множиною рук. Жанр виконавця — жанр, тегами якого користувачі позначали його найчастіше."""
    p = data.D + 'hetrec2011-lastfm-2k/'
    uta = pd.read_csv(p + 'user_taggedartists.dat', sep='\t')
    tags = pd.read_csv(p + 'tags.dat', sep='\t', encoding='latin-1')
    t2g = {t: g for g, ts in GENRE_TAGS.items() for t in ts}
    uta['g'] = uta.tagID.map(tags.set_index('tagID').tagValue.str.lower().str.strip()).map(t2g)
    artist_genre = uta.dropna(subset=['g']).groupby(['artistID', 'g']).size().unstack(fill_value=0).idxmax(axis=1)
    ua = d['ua']
    arms = ua.groupby('a').u.nunique().reset_index().sort_values(['u', 'a'], ascending=[False, True]).a.values[:20]
    rest = ua[~ua.a.isin(arms)].assign(g=lambda t: t.a.map(artist_genre)).dropna(subset=['g'])
    user_genre = rest.groupby(['u', 'g']).w.sum().unstack(fill_value=0).idxmax(axis=1)
    users = np.sort(ua.u.unique())
    return user_genre.reindex(users).fillna(NO_GENRE).to_numpy(dtype=object)


def segments(res, dom):
    """Сегменти користувачів: стать × вік (MovieLens) або жанр прослуховувань (Last.fm)."""
    d = res.ds[dom]
    if dom == 'ml':
        u = d['users']
        age = np.digitize(u.age.values, [25, 35, 45])
        ages = ['≤24', '25–34', '35–44', '45+']
        lab = np.array([('Ч ' if g == 'M' else 'Ж ') + ages[k] for g, k in zip(u.gender.values, age)])
        return lab, [f'{s} {a}' for s in 'ЧЖ' for a in ages]
    return genre_groups(d), GENRES


def lift_table(res, dom):
    """Ліфт μ_a(s)/μ_a і скориговані за Холмом p-значення χ²-тесту незалежності нагороди від сегмента."""
    R = res.ds[dom]['R']
    lab, order = segments(res, dom)
    L = np.array([R[lab == s].mean(0) / R.mean(0) for s in order])
    keep = np.isin(lab, order)
    p = np.array([stats.chi2_contingency(pd.crosstab(lab[keep], R[keep, a]).values)[1] for a in range(R.shape[1])])
    o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i]); adj[i] = min(run, 1.0)
    return L, adj, lab, order


def segment_rewards(res, dom, algos=('ts', 'lin1', 'lin2')):
    """Середня нагорода на кроках t > T/2 за сегментами і μ*_s (нагорода руки a* у сегменті)."""
    R = res.ds[dom]['R']
    lab, order = segments(res, dom)
    U = np.stack([B.user_sequence(len(R), T, s) for s in range(50)])
    S = lab[U][:, T // 2:]
    out = {}
    for a in algos:
        r = res.rew(dom, *res.tuned(dom)[a])[:, T // 2:]
        out[a] = [np.mean([r[k][S[k] == s].mean() for k in range(len(r))]) for s in order]  # середнє за повторами
    a_star = R.mean(0).argmax()
    out['mu_s'] = [R[lab == s, a_star].mean() for s in order]
    return out, lab, order


# ---------- рисунки роботи ----------
def thesis(res):
    setup('thesis')
    col = PASTEL
    six = ['rand', 'eps', 'ucb', 'ts', 'lin1', 'lin2']
    for fname, fn in (('fig5_4_learning.png', learning), ('fig5_5_gain.png', gain)):
        fig, ax = plt.subplots(figsize=(6.3, 3.4))
        fn(res, 'ml', ax, 'thesis', six, col)
        if fn is learning:
            ax.set_ylabel('середня нагорода в блоці')
        ax.legend(ncol=3, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.2))
        fig.savefig(fname); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.8), sharey=True)
    sensitivity('tune.npz', res, 'ml', axes, col)
    fig.savefig('fig5_7_sensitivity.png'); plt.close(fig)
    # рука Last.fm: частка слухачів (сірий) і середня нагорода μ_a (синій)
    d = res.ds['lfm']
    x = np.arange(d['R'].shape[1])
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    ax.bar(x, d['Rated'].mean(0), width=0.75, color='#D9D9D9', label='частка користувачів, що слухали виконавця')
    ax.bar(x, d['R'].mean(0), width=0.75, color=col['lin1'], label='середня нагорода руки $\\mu_a$')
    ax.axhline(res.mu_star('lfm'), color='k', ls='--', lw=0.9)
    ax.set_xticks(x, d['arm_names'], rotation=60, ha='right', fontsize=9)
    ax.set_ylabel('частка користувачів')
    ax.legend(loc='upper right', fontsize=9)
    fig.savefig('fig6_2_arms.png'); plt.close(fig)
    # ліфт за жанровими сегментами Last.fm (стиль рис. 5.3)
    L, adj, lab, order = lift_table(res, 'lfm')
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    im = ax.imshow(np.log2(np.clip(L, 2 ** -3, 2 ** 3)), cmap='RdBu_r', vmin=-3, vmax=3, aspect='auto')
    for i in range(L.shape[0]):
        for j in range(L.shape[1]):
            v = np.log2(max(L[i, j], 2 ** -3))
            ax.text(j, i, f'{L[i, j]:.1f}', ha='center', va='center', fontsize=6.5, color='white' if abs(v) > 1.8 else 'black')
    ax.set_yticks(range(len(order)), [f'{s} (n={(lab == s).sum()})' for s in order], fontsize=9)
    names = [n + ('*' if q < 0.05 else '') for n, q in zip(res.ds['lfm']['arm_names'], adj)]
    ax.set_xticks(range(len(names)), names, rotation=60, ha='right', fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label('log$_2$(ліфт)')
    fig.savefig('fig6_3_lift.png'); plt.close(fig)
    # середня нагорода за сегментами (t > 5000)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2), gridspec_kw={'width_ratios': [8, 6]}, sharey=True)
    for ax, dom, letter in zip(axes, ('ml', 'lfm'), 'аб'):
        out, lab, order = segment_rewards(res, dom)
        xx = np.arange(len(order))
        for k, a in enumerate(('ts', 'lin1', 'lin2')):
            ax.bar(xx + (k - 1) * 0.27, out[a], width=0.27, color=col[a], label=name('thesis', a, dom) if dom == 'ml' or a == 'lin1' else None)
        ax.hlines(out['mu_s'], xx - 0.42, xx + 0.42, color='k', lw=1.4, label='рука $a^*$ для всіх' if dom == 'ml' else None)
        ax.set_xticks(xx, order, rotation=40, ha='right', fontsize=8.5)
        ax.set_title(f'{letter}) {TITLE[dom]}', loc='left', fontsize=10)
    axes[0].set_ylabel('середня нагорода, t > 5000')
    fig.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.1), fontsize=8.5)
    fig.savefig('fig6_8_segments.png'); plt.close(fig)


def groups(res):
    """Числові характеристики жанрових сегментів Last.fm (п. 6.2.3, 6.4.3, 6.5.1)."""
    L, adj, lab, order = lift_table(res, 'lfm')
    names = res.ds['lfm']['arm_names']
    print('розміри:', {s: int((lab == s).sum()) for s in order + [NO_GENRE]})
    print(f'неоднорідність значуща (Холм, 0.05) для {(adj < 0.05).sum()} рук із {len(adj)}; ліфт від {L.min():.2f} до {L.max():.2f}')
    print(f'частка клітинок з ліфтом < 0.5 або > 2: {np.mean((L < 0.5) | (L > 2)):.2f}')
    for s, row in zip(order, L):
        top = np.argsort(-row)[:4]
        print(f'  {s:15s}', ', '.join(f'{names[a]} {row[a]:.1f}' for a in top), f'| a*: {row[res.ds["lfm"]["R"].mean(0).argmax()]:.1f}')
    for dom in ('ml', 'lfm'):
        out, lab, order = segment_rewards(res, dom)
        w = np.array([(lab == s).mean() for s in order])
        r2 = res.rew(dom, *res.tuned(dom)['lin2'])[:, T // 2:].mean(1).mean()
        print(dom, f'загальний виграш LinUCB (поведінковий) на t > {T // 2}: {r2 - res.mu_star(dom):+.4f}')
        for k, s in enumerate(order):
            print(f'  {s:15s} w={w[k]:.3f} mu_s={out["mu_s"][k]:.3f} TS={out["ts"][k]:.3f} '
                  f'Lin1={out["lin1"][k]:.3f} Lin2={out["lin2"][k]:.3f} внесок Lin2={w[k] * (out["lin2"][k] - out["mu_s"][k]):+.4f}')
    # вибір рук LinUCB з поведінковим контекстом на останніх 2000 кроках за сегментами
    z = res.z[key('lfm', *res.tuned('lfm')['lin2']) + '#arms']
    lab, order = segments(res, 'lfm')
    U = np.stack([B.user_sequence(len(lab), T, s) for s in range(50)])
    S, A = lab[U][:, -2000:], z[:, -2000:]
    for s in order:
        sh = np.bincount(A[S == s], minlength=20) / (S == s).sum()
        print(f'  LinUCB {s:15s}', ', '.join(f'{names[a]} {sh[a]:.2f}' for a in np.argsort(-sh)[:3]))


# ---------- рисунки презентації ----------
def slides(res, gray=False):
    setup('slides')
    col = GRAY if gray else PASTEL
    four = ['ucb', 'ts', 'lin1', 'lin2']
    # динаміка навчання
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.08))
    for ax, dom in zip(axes, ('ml', 'lfm')):
        learning(res, dom, ax, 'slides', four, col)
        ax.set_title(TITLE[dom])
    axes[0].set_ylabel('середня нагорода')
    h, l = axes[0].get_legend_handles_labels()
    l[2] = 'LinUCB, демографічні / тегові ознаки'
    fig.legend(h, l, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 0.0), fontsize=15)
    fig.savefig('slide_learning.png'); plt.close(fig)
    # підсумкова середня нагорода
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    shades = ['#D9D9D9', '#BFBFBF', '#A6A6A6', '#8C8C8C', '#595959', '#000000'] if gray else [PASTEL[a] for a in ('rand', 'eps', 'ucb', 'ts', 'lin1', 'lin2')]
    for ax, dom in zip(axes, ('ml', 'lfm')):
        six = ['rand', 'eps', 'ucb', 'ts', 'lin1', 'lin2']
        m = [res.rew(dom, *res.tuned(dom)[a]).mean(1).mean() for a in six]
        y = np.arange(len(six))[::-1]
        ax.barh(y, m, color=shades, height=0.62)
        for yi, v, sh in zip(y, m, shades):
            ax.text(v - 0.006, yi, f'{v:.3f}', va='center', ha='right', fontsize=15,
                    color='white' if sh in ('#595959', '#000000') else 'black')
        ax.set_yticks(y, [name('slides', a, dom).replace(', ', ',\n') for a in six])
        ax.axvline(res.mu_star(dom), color='k', ls='--', lw=1.2)
        ax.set_ylim(-0.6, len(six) + 0.2)
        ax.text(res.mu_star(dom), len(six) - 0.3, f' μ* = {res.mu_star(dom):.3f}', fontsize=14)
        ax.set_title(TITLE[dom], pad=10)
        ax.set_xlim(0, max(m) * 1.18)
    fig.tight_layout()
    fig.savefig('slide_final.png'); plt.close(fig)
    # популярність об'єктів
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.08))
    for ax, dom, yl in zip(axes, ('ml', 'lfm'), ('кількість оцінок', 'кількість слухачів')):
        c = popularity(res.ds[dom], dom)
        r = np.arange(1, len(c) + 1)
        ax.loglog(r, c, color='0.55' if gray else '#6FA8DC', lw=2, drawstyle='steps-post')
        ax.loglog(r[:20], c[:20], 'o', color='k' if gray else '#CC0000', ms=6, label='20 рук')
        ax.set_title(TITLE[dom]); ax.set_xlabel('ранг об’єкта'); ax.set_ylabel(yl)
        ax.legend(loc='lower left')
    fig.tight_layout()
    fig.savefig('slide_popularity.png'); plt.close(fig)
    # ліфт за сегментами (теплові карти)
    for dom, arms in (('ml', ARMS_UA['ml']), ('lfm', ARMS_UA['lfm'])):
        R = res.ds[dom]['R'].astype(float)
        lab, order = segments(res, dom)
        L = np.array([R[lab == s].mean(0) / R.mean(0) for s in order])
        fig, ax = plt.subplots(figsize=(8.5, 4.4 if dom == 'ml' else 3.9))
        im = ax.imshow(np.clip(L, 0.18, 5.7), cmap='Greys' if gray else 'RdBu_r', norm=LogNorm(0.18, 5.7), aspect='auto')
        ax.set_yticks(range(len(order)), order)
        ax.set_xticks(range(len(arms)), arms, rotation=55, ha='right', fontsize=13)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cb.set_ticks([0.2, 0.5, 1, 2, 5], labels=['×0.2', '×0.5', '×1', '×2', '×5'])
        cb.minorticks_off()
        fig.savefig(f'slide_lift_{dom}.png'); plt.close(fig)
    # нагорода за сегментами
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.59), sharey=True)
    for ax, dom, ttl in zip(axes, ('ml', 'lfm'), ('Фільми: групи за статтю і віком', 'Музика: групи за жанрами')):
        R = res.ds[dom]['R']
        lab, order = segments(res, dom)
        U = np.stack([B.user_sequence(len(R), T, s) for s in range(50)])
        S = lab[U][:, T // 2:]
        x = np.arange(len(order))
        for k, (a, c) in enumerate((('ts', '#BFBFBF' if gray else PASTEL['ts']), ('lin2', '#000000' if gray else PASTEL['lin2']))):
            r = res.rew(dom, *res.tuned(dom)[a])[:, T // 2:]
            m = [r[S == s].mean() for s in order]
            ax.bar(x + (k - 0.5) * 0.4, m, width=0.4, color=c, label=name('slides', a, dom))
        ax.set_xticks(x, order, rotation=35, ha='right', fontsize=13)
        ax.set_title(ttl)
    axes[0].set_ylabel('середня нагорода\n(кроки 5001–10 000)')
    axes[0].legend(loc='upper right', fontsize=13)
    fig.tight_layout()
    fig.savefig('slide_segments.png'); plt.close(fig)
    # офлайн-оцінка і фактичний виграш
    cases, off, on = [], [], []
    for dom in ('ml', 'lfm'):
        R, mu = res.ds[dom]['R'], res.mu_star(dom)
        for ctx, a in zip(CTX[dom], ('lin1', 'lin2')):
            off.append(offline.cv_informativeness(R, res.ds[dom]['X'][ctx])['v_cv'] - mu)
            on.append(res.rew(dom, *res.tuned(dom)[a]).mean(1).mean() - mu)
            cases.append(('Фільми' if dom == 'ml' else 'Музика') + ',\n' + {'Демографічний': 'демографічні', 'Теговий': 'тегові',
                                                                           'Поведінковий': 'поведінкові'}[ctx] + ' ознаки')
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    x = np.arange(4)
    ax.bar(x - 0.2, off, 0.4, color='#BFBFBF', label='оцінка до запуску')
    ax.bar(x + 0.2, on, 0.4, color='#000000' if gray else '#1F3A5F', label='фактичний виграш LinUCB')
    for xi, a, b in zip(x, off, on):
        ax.text(xi - 0.2, a + 0.004, f'+{a:.3f}', ha='center', fontsize=14)
        ax.text(xi + 0.2, b + 0.004, f'+{b:.3f}', ha='center', fontsize=14, fontweight='bold')
    ax.set_xticks(x, cases, fontsize=14)
    ax.set_ylabel('виграш відносно μ*')
    ax.legend(loc='upper left')
    fig.savefig('slide_offline.png'); plt.close(fig)


ARMS_UA = {
    'ml': ['Зоряні війни', 'Контакт', 'Фарго', 'Повернення джедая', 'Брехун, брехун', 'Англійський пацієнт', 'Крик',
           'Історія іграшок', 'Літак президента', 'День незалежності', 'Індіана Джонс', 'Хрещений батько',
           'Кримінальне чтиво', '12 мавп', 'Мовчання ягнят', 'Джеррі Магвайр', 'Скеля', 'Імперія завдає удару',
           'Зоряний шлях: Перший контакт', 'Назад у майбутнє'],
    'lfm': ['Леді Гага', 'Брітні Спірс', 'Ріанна', 'Бітлз', 'Кеті Перрі', 'Мадонна', 'Аврил Лавін', 'Крістіна Агілера',
            'М’юз', 'Парамор', 'Бейонсе', 'Редіогед', 'Колдплей', 'Кеша', 'Шакіра', 'Пінк', 'Кіллерс',
            'Блек Айд Піс', 'Кайлі Міноуг', 'Майлі Сайрус']}

if __name__ == '__main__':
    res = Results()
    if sys.argv[1] == 'slides':
        slides(res, gray=sys.argv[2:] == ['gray'])
    else:
        {'thesis': thesis, 'groups': groups}[sys.argv[1]](res)
