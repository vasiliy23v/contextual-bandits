"""Побудова середовищ контекстного бандита з відкритих наборів даних MovieLens 100K та Last.fm HetRec 2011.

Очікувана структура каталогу даних (шлях задається змінною середовища BANDIT_DATA, типово ./data):
    data/ml-100k/u.data, u.item, u.user                  — архів ml-100k.zip (GroupLens)
    data/hetrec2011-lastfm-2k/user_artists.dat, artists.dat,
        user_taggedartists.dat, tags.dat                 — архів hetrec2011-lastfm-2k.zip (GroupLens)
"""
import os
import re
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

D = os.environ.get('BANDIT_DATA', 'data').rstrip('/') + '/'
K = 20        # кількість рук
SVD_DIM = 10  # розмірність вкладень для поведінкового і тегового контекстів
SEED = 0


def _finalize(Z):
    """z-нормування ознак, масштаб 1/sqrt(p), додавання вільного члена (формула (5.7))."""
    Z = np.asarray(Z, dtype=float)
    keep = Z.std(0) > 0
    Z = Z[:, keep]
    Z = (Z - Z.mean(0)) / Z.std(0)
    Z = Z / np.sqrt(Z.shape[1])
    return np.hstack([np.ones((Z.shape[0], 1)), Z])


GENRES = ['unknown', 'Action', 'Adventure', 'Animation', "Children's", 'Comedy', 'Crime', 'Documentary', 'Drama',
          'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']


def load_movielens():
    p = D + 'ml-100k/'
    r = pd.read_csv(p + 'u.data', sep='\t', header=None, names=['u', 'i', 'rating', 'ts'])
    it = pd.read_csv(p + 'u.item', sep='|', header=None, encoding='latin-1',
                     names=['i', 'title_full', 'date', 'video', 'url'] + GENRES)
    us = pd.read_csv(p + 'u.user', sep='|', header=None, names=['u', 'age', 'gender', 'occupation', 'zip'])
    yr = it.title_full.str.extract(r'\((\d{4})\)\s*$')[0]
    it['year'] = yr.fillna(0).astype(int)
    it['title'] = it.title_full.str.replace(r'\s*\(\d{4}\)\s*$', '', regex=True)
    it['genres'] = [' '.join(g for g in GENRES if row[g] == 1) for _, row in it.iterrows()]

    # --- очищення: дублікати фільмів (однакова повна назва з роком, різні ідентифікатори)
    canon = it.groupby('title_full').i.min()
    n_dup_titles = int((it.groupby('title_full').i.nunique() > 1).sum())
    imap = dict(zip(it.i, it.title_full.map(canon)))
    r['i'] = r.i.map(imap)
    n_before = len(r)
    r = r.groupby(['u', 'i'], as_index=False).agg(rating=('rating', 'mean'), ts=('ts', 'min'))
    n_both = n_before - len(r)
    it = it[it.i.isin(canon.values)].copy()

    users = np.sort(us.u.unique())
    uidx = {u: k for k, u in enumerate(users)}
    cnt = r.groupby('i').size().rename('n').reset_index().sort_values(['n', 'i'], ascending=[False, True]).set_index('i').n
    arms = list(cnt.index[:K])
    arm_names = [it.set_index('i').title[a] for a in arms]

    R = np.zeros((len(users), K), dtype=np.int8)
    rr = r[r.i.isin(arms)]
    aidx = {a: k for k, a in enumerate(arms)}
    for u, i, s in zip(rr.u, rr.i, rr.rating):
        R[uidx[u], aidx[i]] = 1 if s >= 4 else 0
    Rated = np.zeros_like(R)
    for u, i in zip(rr.u, rr.i):
        Rated[uidx[u], aidx[i]] = 1

    # --- контекст C1: демографія
    us = us.set_index('u').loc[users]
    occ = pd.get_dummies(us.occupation)
    occ = occ.drop(columns=['other'])
    Zdemo = np.column_stack([us.age.values, (us.gender == 'M').astype(float).values, occ.values.astype(float)])
    X_demo = _finalize(Zdemo)

    # --- контекст C2: історія оцінок фільмів, що НЕ входять до множини рук
    rn = r[~r.i.isin(arms)].copy()
    rn['c'] = rn.rating - rn.groupby('u').rating.transform('mean')
    items = np.sort(rn.i.unique())
    iidx = {i: k for k, i in enumerate(items)}
    M = csr_matrix((rn.c.values + 0.0, ([uidx[u] for u in rn.u], [iidx[i] for i in rn.i])),
                   shape=(len(users), len(items)))
    svd = TruncatedSVD(SVD_DIM, random_state=SEED)
    Zb = svd.fit_transform(M)
    X_beh = _finalize(Zb)

    info = dict(n_ratings_raw=n_before, n_ratings=len(r), n_users=len(users), n_items=it.i.nunique(),
                n_dup_titles=n_dup_titles, n_rated_both=n_both, svd_expl=svd.explained_variance_ratio_.sum(),
                arms_count=cnt.values[:K].tolist())
    return dict(name='MovieLens 100K', R=R, Rated=Rated, X={'Демографічний': X_demo, 'Поведінковий': X_beh},
                arm_names=arm_names, ratings=r, users=us.reset_index(), items=it, info=info)


def load_lastfm():
    p = D + 'hetrec2011-lastfm-2k/'
    ua = pd.read_csv(p + 'user_artists.dat', sep='\t')
    ua.columns = ['u', 'a', 'w']
    ar = pd.read_csv(p + 'artists.dat', sep='\t')
    uta = pd.read_csv(p + 'user_taggedartists.dat', sep='\t')
    tags = pd.read_csv(p + 'tags.dat', sep='\t', encoding='latin-1')

    users = np.sort(ua.u.unique())
    uidx = {u: k for k, u in enumerate(users)}
    cnt = ua.groupby('a').u.nunique().rename('n').reset_index().sort_values(['n', 'a'], ascending=[False, True]).set_index('a').n
    arms = list(cnt.index[:K])
    arm_names = [ar.set_index('id').name[a] for a in arms]
    aidx = {a: k for k, a in enumerate(arms)}

    med = ua.groupby('u').w.transform('median')
    ua['top'] = (ua.w >= med).astype(int)
    R = np.zeros((len(users), K), dtype=np.int8)
    Listened = np.zeros_like(R)
    sub = ua[ua.a.isin(arms)]
    for u, a, t in zip(sub.u, sub.a, sub.top):
        R[uidx[u], aidx[a]] = t
        Listened[uidx[u], aidx[a]] = 1

    # --- контекст C2: історія прослуховувань виконавців поза множиною рук
    un = ua[~ua.a.isin(arms)].copy()
    un['v'] = np.log1p(un.w)
    un['v'] = un.v / un.groupby('u').v.transform(lambda s: np.sqrt((s ** 2).sum()))
    items = np.sort(un.a.unique())
    iidx = {i: k for k, i in enumerate(items)}
    M = csr_matrix((un.v.values, ([uidx[u] for u in un.u], [iidx[i] for i in un.a])), shape=(len(users), len(items)))
    svd = TruncatedSVD(SVD_DIM, random_state=SEED)
    X_beh = _finalize(svd.fit_transform(M))

    # --- контекст C3: теги, якими користувач позначав виконавців поза множиною рук
    ut = uta[(~uta.artistID.isin(arms)) & (uta.userID.isin(users))]
    tg = ut.groupby(['userID', 'tagID']).size().reset_index(name='n')
    tag_ids = np.sort(tg.tagID.unique())
    tidx = {t: k for k, t in enumerate(tag_ids)}
    T = csr_matrix((np.log1p(tg.n.values).astype(float), ([uidx[u] for u in tg.userID], [tidx[t] for t in tg.tagID])),
                   shape=(len(users), len(tag_ids)))
    df = np.asarray((T > 0).sum(0)).ravel()
    idf = np.log((1 + len(users)) / (1 + df)) + 1
    T = T.multiply(idf).tocsr()
    norms = np.sqrt(np.asarray(T.multiply(T).sum(1)).ravel())
    norms[norms == 0] = 1
    T = csr_matrix(T.multiply(1 / norms[:, None]))
    svd_t = TruncatedSVD(SVD_DIM, random_state=SEED)
    X_tag = _finalize(svd_t.fit_transform(T))
    has_tags = np.asarray((T > 0).sum(1)).ravel() > 0

    # жанрові теги для опису рук
    tname = tags.set_index('tagID').tagValue
    arm_tags = []
    for a in arms:
        t = uta[uta.artistID == a].tagID.value_counts().head(3).index
        arm_tags.append(', '.join(tname[x] for x in t))

    info = dict(n_records=len(ua), n_users=len(users), n_items=ua.a.nunique(), n_tag_assign=len(uta),
                n_tags=uta.tagID.nunique(), share_users_tags=has_tags.mean(), total_plays=int(ua.w.sum()),
                svd_expl=svd.explained_variance_ratio_.sum(), arms_count=cnt.values[:K].tolist())
    return dict(name='Last.fm HetRec 2011', R=R, Rated=Listened, X={'Теговий': X_tag, 'Поведінковий': X_beh},
                arm_names=arm_names, arm_tags=arm_tags, ua=ua, info=info, has_tags=has_tags)


if __name__ == '__main__':
    for f in (load_movielens, load_lastfm):
        d = f()
        print(d['name'], d['info'])
        print(' R shape', d['R'].shape, 'mean', d['R'].mean().round(4), 'per-arm', d['R'].mean(0).round(3))
        print(' arms', d['arm_names'])
        for k, X in d['X'].items():
            print(' ctx', k, X.shape, 'mean ||x||^2', (X ** 2).sum(1).mean().round(3))
