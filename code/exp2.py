"""Deeper experiments: score ablation, clusterer ablation, review-priority ranking, gap-volume law,
CLINC150 replication with real out-of-scope noise. Banking77 (CC BY 4.0), CLINC150 (CC BY 3.0)."""
import sys, json, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans, AgglomerativeClustering, HDBSCAN
from sklearn.metrics import silhouette_score, roc_auc_score
from sklearn.preprocessing import normalize
from scipy.sparse import hstack
D = __import__('os').path.dirname(__import__('os').path.abspath(__file__)) + '/'
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 15
ALPHA = 0.10

def load(ds):
    if ds == 'banking77':
        tr = pd.read_csv(D + 'train.csv'); te = pd.read_csv(D + 'test.csv'); oos = None
        return tr.text.values, tr.category.values, te.text.values, te.category.values, None
    j = json.load(open(D + 'clinc.json'))
    f = lambda k: ([x[0] for x in j[k]], [x[1] for x in j[k]])
    a, b = f('train'); c, d = f('test'); o, _ = f('oos_test')
    return np.array(a), np.array(b), np.array(c), np.array(d), np.array(o)

def cluster(Z, method, rng, kmin=4, kmax=40):
    n = len(Z)
    if method == 'hdbscan':
        lab = HDBSCAN(min_cluster_size=8).fit_predict(Z); return lab
    best = (-1, None)
    for k in range(kmin, min(kmax, n // 5) + 1, 3):
        if method == 'kmeans': lab = KMeans(k, n_init=3, random_state=int(rng.integers(1e9))).fit_predict(Z)
        else: lab = AgglomerativeClustering(k, linkage='ward').fit_predict(Z)
        s = silhouette_score(Z, lab, sample_size=min(n, 1200), random_state=0)
        if s > best[0]: best = (s, lab)
    return best[1]

def evaluate(lab, y, gap, novelty, Z):
    """recall of gap intents, cluster precision, review-priority ranking quality"""
    cl = [c for c in np.unique(lab) if c >= 0]
    info = []
    found = set()
    for c in cl:
        m = lab == c; v, cn = np.unique(y[m], return_counts=True); maj = v[cn.argmax()]; pur = cn.max() / m.sum()
        good = (maj in gap) and pur >= .5
        cen = Z[m].mean(0); coh = float((Z[m] @ cen / (np.linalg.norm(cen) + 1e-9)).mean())
        info.append(dict(c=c, size=int(m.sum()), nov=float(novelty[m].mean()), coh=coh, good=good, maj=maj,
                         cov=float((y[m] == maj).sum() / max((y == maj).sum(), 1))))
        if good and info[-1]['cov'] >= .3: found.add(maj)
    g_present = [g for g in gap if (y == g).any()]
    rec = len(found) / max(len(g_present), 1)
    if not info: return dict(recall=0, cprec=0), None
    I = pd.DataFrame(info)
    out = dict(recall=rec, cprec=I.good.mean(), K=len(I))
    ranks = {'size': -I['size'], 'novelty': -I.nov, 'priority': -(I['size'] * I.nov * I.coh), 'random': np.random.default_rng(0).random(len(I))}
    for name, r in ranks.items():
        order = I.iloc[np.argsort(np.asarray(r), kind='stable')]
        top = order.good.values
        for k in (5, 10): out[f'p@{k}_{name}'] = top[:k].mean() if len(top) else 0
        # clusters read until half of gap intents found (None if never)
        seen = set(); cost = np.nan
        for i, (_, row) in enumerate(order.iterrows(), 1):
            if row.good: seen.add(row.maj)
            if len(seen) >= max(1, int(np.ceil(.5 * len(g_present)))): cost = i; break
        out[f'cost50_{name}'] = cost
    return out, I

rows = []; t0 = time.time()
for ds in ['banking77', 'clinc150']:
    xtr, ytr, xte, yte, xoos = load(ds)
    intents = sorted(set(ytr) - {'oos'})
    wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tol=None) if False else TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    cv = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    allt = np.concatenate([xtr, xte] + ([xoos] if xoos is not None else []))
    wv.fit(allt); cv.fit(allt)
    feat = lambda t: hstack([wv.transform(t), cv.transform(t)]).tocsr()
    Xtr, Xte = feat(xtr), feat(xte); Xoos = feat(xoos) if xoos is not None else None
    svd = TruncatedSVD(100, random_state=0).fit(np.vstack([Xtr[:2000].toarray()[:, :0]]) if False else Xtr)
    Ztr = normalize(svd.transform(Xtr)); Zte = normalize(svd.transform(Xte)); Zoos = normalize(svd.transform(Xoos)) if Xoos is not None else None
    G = 10 if ds == 'banking77' else 15
    noise_levels = [0.0] if ds == 'banking77' else [0.0, 0.1, 0.2]
    reps = REPS if ds == 'banking77' else max(8, REPS // 2)
    for rep in range(reps):
        rng = np.random.default_rng(777 + rep)
        gap = set(rng.choice(intents, G, replace=False)); cov = [i for i in intents if i not in gap]
        ic = np.where(np.isin(ytr, cov))[0]; rng.shuffle(ic); nc = int(.2 * len(ic)); cal, fit = ic[:nc], ic[nc:]
        clf = SGDClassifier(loss='log_loss', alpha=2e-6, max_iter=40, tol=None, random_state=rep).fit(Xtr[fit], ytr[fit])
        def scores(X, Z):
            P = clf.predict_proba(X); s = np.sort(P, 1)
            ent = -(P * np.log(P + 1e-12)).sum(1)
            # kNN novelty: cosine distance to nearest covered training point
            sim = Z @ Ztr[fit].T; knn = 1 - sim.max(1)
            return dict(maxprob=-P.max(1), margin=-(s[:, -1] - s[:, -2]), entropy=ent, knn=knn), P  # higher = more novel
        Scal, _ = scores(Xtr[cal], Ztr[cal]); Ste, Pte = scores(Xte, Zte)
        yy = yte; ig = np.isin(yy, list(gap))
        for noise in noise_levels:
            # build pool: covered + gap + OOS noise
            if noise > 0:
                nn = int(noise * len(yy)); oi = rng.choice(len(yoos := xoos), nn, replace=False)
                So, Po = scores(Xoos[oi], Zoos[oi])
                S = {k: np.concatenate([Ste[k], So[k]]) for k in Ste}; Z = np.vstack([Zte, Zoos[oi]]); Pm = np.concatenate([Pte.max(1), Po.max(1)])
                y = np.concatenate([yy, np.array(['oos'] * nn)]); isgap = np.concatenate([ig, np.zeros(nn, bool)])
            else:
                S = Ste; Z = Zte; Pm = Pte.max(1); y = yy; isgap = ig
            base = dict(ds=ds, rep=rep, g=G, noise=noise)
            # --- A: score ablation (kmeans) ---
            for sname in S:
                tau = np.quantile(Scal[sname], 1 - ALPHA)       # reject if novelty-score > tau
                Rm = S[sname] > tau
                auc = roc_auc_score(isgap[~(y == 'oos')] if noise > 0 else isgap, S[sname][~(y == 'oos')] if noise > 0 else S[sname])
                if Rm.sum() < 30: continue
                lab = cluster(Z[Rm], 'kmeans', rng); ev, I = evaluate(lab, y[Rm], gap, 1 - Pm[Rm], Z[Rm])
                rows.append(dict(**base, exp='score', variant=sname, auc=auc, pool=int(Rm.sum()), cov_rej=float(Rm[~isgap & (y != 'oos')].mean()),
                                 gap_rej=float(Rm[isgap].mean()), contam=float((~isgap[Rm]).mean()), oos_share=float((y[Rm] == 'oos').mean()), **ev))
                if sname == 'maxprob':
                    pool_idx = np.where(Rm)[0]
                    # --- B: clusterer ablation ---
                    for cm in ['agglo', 'hdbscan']:
                        lab2 = cluster(Z[Rm], cm, rng); ev2, _ = evaluate(lab2, y[Rm], gap, 1 - Pm[Rm], Z[Rm])
                        rows.append(dict(**base, exp='clusterer', variant=cm, pool=int(Rm.sum()), **ev2))
                    rows.append(dict(**base, exp='clusterer', variant='kmeans', pool=int(Rm.sum()), **ev))
                    # --- D: gap volume law (subsample gap queries) ---
                    if noise == 0 and ds == 'banking77':
                        for gn in (3, 5, 10, 20, 40):
                            keep = np.ones(len(y), bool)
                            for gi in gap:
                                ix = np.where(y == gi)[0]
                                if len(ix) > gn: keep[rng.choice(ix, len(ix) - gn, replace=False)] = False
                            Rk = Rm & keep
                            if Rk.sum() < 30: continue
                            lab3 = cluster(Z[Rk], 'kmeans', rng); ev3, _ = evaluate(lab3, y[Rk], gap, 1 - Pm[Rk], Z[Rk])
                            rows.append(dict(**base, exp='volume', variant=gn, pool=int(Rk.sum()), **ev3))
        print(ds, rep, round(time.time() - t0), flush=True)
        pd.DataFrame(rows).to_csv(D + 'results2.csv', index=False)
print('done')
