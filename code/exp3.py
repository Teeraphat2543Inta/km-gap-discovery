"""Depth experiments 3: (H) third dataset HWU64-style home-domain data with natural class imbalance,
(Q) assistant-quality sweep, (P) per-gap detectability model, (N) noise-robust pool filters on CLINC150."""
import os, sys, json, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from scipy.sparse import hstack
D = os.path.dirname(os.path.abspath(__file__)) + '/'
PART = sys.argv[1]; REPS = int(sys.argv[2]); ALPHA = 0.10
t0 = time.time(); rows = []

def kmeans_sil(Z, rng, kmin=4, kmax=40):
    n = len(Z); best = (-1, None)
    for k in range(kmin, min(kmax, n // 5) + 1, 3):
        lab = KMeans(k, n_init=3, random_state=int(rng.integers(1e9))).fit_predict(Z)
        s = silhouette_score(Z, lab, sample_size=min(n, 1200), random_state=0)
        if s > best[0]: best = (s, lab)
    return best[1]

def discover(Z, y, gap, rng, kmin=4, kmax=40):
    lab = kmeans_sil(Z, rng, kmin, kmax); found = {}; per = {}
    for g in gap:
        idx = np.where(y == g)[0]
        if len(idx) == 0: continue
        ok = any(((y[lab == c] == g).mean() >= .5) and ((lab[idx] == c).mean() >= .3) for c in np.unique(lab[idx]))
        found[g] = ok
    good = 0; K = len(np.unique(lab))
    for c in np.unique(lab):
        v, cn = np.unique(y[lab == c], return_counts=True); good += int(v[cn.argmax()] in gap and cn.max() / (lab == c).sum() >= .5)
    return dict(recall=float(np.mean(list(found.values()))) if found else np.nan, cprec=good / K, K=K), found

def make_feats(texts_all):
    wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(texts_all)
    cv = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True, min_df=2).fit(texts_all)
    return lambda t: hstack([wv.transform(t), cv.transform(t)]).tocsr()

def bot(Xfit, yfit, seed): return SGDClassifier(loss='log_loss', alpha=2e-6, max_iter=40, tol=None, random_state=seed).fit(Xfit, yfit)

# ---------------------------------------------------------------- Banking77 base
def banking():
    tr = pd.read_csv(D + 'train.csv'); te = pd.read_csv(D + 'test.csv')
    F = make_feats(pd.concat([tr.text, te.text]).values)
    Xtr, Xte = F(tr.text.values), F(te.text.values)
    svd = TruncatedSVD(100, random_state=0).fit(Xtr)
    return tr.category.values, te.category.values, Xtr, Xte, normalize(svd.transform(Xtr)), normalize(svd.transform(Xte))

if PART in ('Q', 'P'):
    ytr, yte, Xtr, Xte, Ztr, Zte = banking(); intents = sorted(set(ytr))
    cent = {i: normalize(Ztr[ytr == i].mean(0, keepdims=True))[0] for i in intents}

if PART == 'Q':      # assistant-quality sweep
    for frac in (0.1, 0.25, 0.5, 1.0):
        for rep in range(REPS):
            rng = np.random.default_rng(4242 + rep); gap = set(rng.choice(intents, 10, replace=False)); cov = [i for i in intents if i not in gap]
            ic = np.where(np.isin(ytr, cov))[0]; rng.shuffle(ic); ic = ic[:int(frac * len(ic))]
            nc = int(.2 * len(ic)); cal, fit = ic[:nc], ic[nc:]
            clf = bot(Xtr[fit], ytr[fit], rep); sc_cal = clf.predict_proba(Xtr[cal]).max(1)
            P = clf.predict_proba(Xte); ig = np.isin(yte, list(gap)); acc = (clf.classes_[P.argmax(1)][~ig] == yte[~ig]).mean()
            R = (1 - P.max(1)) > np.quantile(1 - sc_cal, 1 - ALPHA)
            o, _ = discover(Zte[R], yte[R], gap, rng)
            rr = rng.choice(len(yte), R.sum(), replace=False); r2, _ = discover(Zte[rr], yte[rr], gap, rng)
            rows.append(dict(part='Q', frac=frac, rep=rep, n_fit=len(fit), acc_cov=acc, cov_rej=R[~ig].mean(), gap_rej=R[ig].mean(), contam=(~ig[R]).mean(),
                             recall=o['recall'], cprec=o['cprec'], recall_random=r2['recall']))
        print('Q', frac, round(time.time() - t0), flush=True); pd.DataFrame(rows).to_csv(D + 'results3_Q.csv', index=False)

if PART == 'P':      # per-gap detectability
    for rep in range(REPS):
        rng = np.random.default_rng(9000 + rep); gap = set(rng.choice(intents, 10, replace=False)); cov = [i for i in intents if i not in gap]
        ic = np.where(np.isin(ytr, cov))[0]; rng.shuffle(ic); nc = int(.2 * len(ic)); cal, fit = ic[:nc], ic[nc:]
        clf = bot(Xtr[fit], ytr[fit], rep); sc_cal = clf.predict_proba(Xtr[cal]).max(1); P = clf.predict_proba(Xte)
        R = (1 - P.max(1)) > np.quantile(1 - sc_cal, 1 - ALPHA)
        o, found = discover(Zte[R], yte[R], gap, rng)
        for g in gap:
            n_pool = int((yte[R] == g).sum()); ig = yte == g
            sims = [float(cent[g] @ cent[c]) for c in cov]
            rows.append(dict(part='P', rep=rep, gap=g, found=int(found.get(g, False)), n_pool=n_pool, rej_rate=n_pool / ig.sum(),
                             sim_nn=max(sims), coh=float((Zte[ig] @ cent[g]).mean()), mean_novelty=float((1 - P.max(1))[ig].mean())))
        print('P', rep, round(time.time() - t0), flush=True); pd.DataFrame(rows).to_csv(D + 'results3_P.csv', index=False)

if PART == 'H':      # third dataset, natural imbalance
    d = pd.read_csv(D + 'hwu.csv', sep=';'); d = d[~d.status.astype(str).str.startswith('IRR')].dropna(subset=['answer_normalised', 'scenario', 'intent'])
    d['label'] = d.scenario + '_' + d.intent; vc = d.label.value_counts(); d = d[d.label.isin(vc[vc >= 50].index)].reset_index(drop=True)
    X_all = d.answer_normalised.astype(str).values; y_all = d.label.values; intents = sorted(set(y_all))
    F = make_feats(X_all); Xf = F(X_all); svd = TruncatedSVD(100, random_state=0).fit(Xf); Zf = normalize(svd.transform(Xf))
    print('HWU', len(d), len(intents), flush=True)
    for rep in range(REPS):
        rng = np.random.default_rng(555 + rep); gap = set(rng.choice(intents, 8, replace=False)); cov = [i for i in intents if i not in gap]
        ic = np.where(np.isin(y_all, cov))[0]; rng.shuffle(ic); n = len(ic)
        fit, cal, tst = ic[:int(.6 * n)], ic[int(.6 * n):int(.8 * n)], ic[int(.8 * n):]
        gi = np.where(np.isin(y_all, list(gap)))[0]; pool_idx = np.concatenate([tst, gi]); y = y_all[pool_idx]; ig = np.isin(y, list(gap))
        clf = bot(Xf[fit], y_all[fit], rep); s_cal = 1 - clf.predict_proba(Xf[cal]).max(1); s = 1 - clf.predict_proba(Xf[pool_idx]).max(1)
        R = s > np.quantile(s_cal, 1 - ALPHA); Z = Zf[pool_idx]
        o, _ = discover(Z[R], y[R], gap, rng); rr = rng.choice(len(y), R.sum(), replace=False); r2, _ = discover(Z[rr], y[rr], gap, rng)
        r3, _ = discover(Z, y, gap, rng, 10, 90)
        rows.append(dict(part='H', rep=rep, g=8, n_stream=len(y), gap_share=ig.mean(), cov_rej=R[~ig].mean(), gap_rej=R[ig].mean(), contam=(~ig[R]).mean(),
                         recall=o['recall'], cprec=o['cprec'], recall_random=r2['recall'], recall_whole=r3['recall']))
        print('H', rep, round(time.time() - t0), flush=True); pd.DataFrame(rows).to_csv(D + 'results3_H.csv', index=False)

if PART == 'N':      # noise-robust filters on CLINC150, calibrating on the validation split
    j = json.load(open(D + 'clinc.json')); f = lambda k: (np.array([x[0] for x in j[k]]), np.array([x[1] for x in j[k]]))
    xtr, ytr = f('train'); xva, yva = f('val'); xte, yte = f('test'); xoos, _ = f('oos_test')
    F = make_feats(np.concatenate([xtr, xva, xte, xoos])); Xtr, Xva, Xte, Xoos = F(xtr), F(xva), F(xte), F(xoos)
    svd = TruncatedSVD(100, random_state=0).fit(Xtr); Zs = {k: normalize(svd.transform(v)) for k, v in dict(tr=Xtr, va=Xva, te=Xte, oos=Xoos).items()}
    intents = sorted(set(ytr) - {'oos'})
    for rep in range(REPS):
        rng = np.random.default_rng(31337 + rep); gap = set(rng.choice(intents, 15, replace=False)); cov = [i for i in intents if i not in gap]
        fit = np.where(np.isin(ytr, cov))[0]; clf = bot(Xtr[fit], ytr[fit], rep)
        vm = np.isin(yva, cov); s_cal = 1 - clf.predict_proba(Xva[vm]).max(1); tau = np.quantile(s_cal, 1 - ALPHA)
        far_cal = 1 - (Zs['va'][vm] @ Zs['tr'][fit].T).max(1); tau_far = np.quantile(far_cal, 0.99)
        for noise in (0.0, 0.1, 0.2):
            nn = int(noise * len(yte)); oi = rng.choice(len(xoos), nn, replace=False) if nn else np.array([], int)
            P = clf.predict_proba(np.vstack([Xte.toarray() if False else Xte, Xoos[oi]]) if False else __import__('scipy.sparse', fromlist=['vstack']).vstack([Xte, Xoos[oi]]))
            Z = np.vstack([Zs['te'], Zs['oos'][oi]]); y = np.concatenate([yte, np.array(['oos'] * nn)]); ig = np.isin(y, list(gap))
            s = 1 - P.max(1); R0 = s > tau; far = 1 - (Z @ Zs['tr'][fit].T).max(1)
            variants = {'baseline': R0.copy(), 'far-filter': R0 & (far <= tau_far)}
            idx = np.where(R0)[0]
            if len(idx) > 60:
                from sklearn.neighbors import NearestNeighbors
                d8 = NearestNeighbors(n_neighbors=9).fit(Z[idx]).kneighbors(Z[idx])[0][:, 1:].mean(1); keep = np.zeros(len(y), bool); keep[idx[d8 <= np.quantile(d8, 0.6)]] = True
                variants['density-filter'] = keep; variants['far+density'] = keep & (far <= tau_far)
            for name, Rm in variants.items():
                if Rm.sum() < 40: continue
                o, _ = discover(Z[Rm], y[Rm], gap, rng)
                rows.append(dict(part='N', rep=rep, noise=noise, variant=name, pool=int(Rm.sum()), oos_share=float((y[Rm] == 'oos').mean()), contam=float((~ig[Rm]).mean()),
                                 gap_keep=float(Rm[ig].mean()), recall=o['recall'], cprec=o['cprec'], cov_rej=float(Rm[(~ig) & (y != 'oos')].mean())))
        print('N', rep, round(time.time() - t0), flush=True); pd.DataFrame(rows).to_csv(D + 'results3_N.csv', index=False)

if PART == 'S':      # HWU: cap gap queries per intent (varies gap prevalence and volume)
    d = pd.read_csv(D + 'hwu.csv', sep=';'); d = d[~d.status.astype(str).str.startswith('IRR')].dropna(subset=['answer_normalised', 'scenario', 'intent'])
    d['label'] = d.scenario + '_' + d.intent; vc = d.label.value_counts(); d = d[d.label.isin(vc[vc >= 50].index)].reset_index(drop=True)
    X_all = d.answer_normalised.astype(str).values; y_all = d.label.values; intents = sorted(set(y_all))
    F = make_feats(X_all); Xf = F(X_all); svd = TruncatedSVD(100, random_state=0).fit(Xf); Zf = normalize(svd.transform(Xf))
    for rep in range(REPS):
        rng = np.random.default_rng(555 + rep); gap = set(rng.choice(intents, 8, replace=False)); cov = [i for i in intents if i not in gap]
        ic = np.where(np.isin(y_all, cov))[0]; rng.shuffle(ic); n = len(ic)
        fit, cal, tst = ic[:int(.6 * n)], ic[int(.6 * n):int(.8 * n)], ic[int(.8 * n):]
        clf = bot(Xf[fit], y_all[fit], rep); s_cal = 1 - clf.predict_proba(Xf[cal]).max(1); tau = np.quantile(s_cal, 1 - ALPHA)
        for cap in (25, 50, 100, 10**6):
            gi = []
            for g in gap:
                ix = np.where(y_all == g)[0]; gi.extend(rng.choice(ix, min(cap, len(ix)), replace=False))
            pool_idx = np.concatenate([tst, np.array(gi)]); y = y_all[pool_idx]; ig = np.isin(y, list(gap))
            s = 1 - clf.predict_proba(Xf[pool_idx]).max(1); R = s > tau; Z = Zf[pool_idx]
            o, _ = discover(Z[R], y[R], gap, rng); rr = rng.choice(len(y), R.sum(), replace=False); r2, _ = discover(Z[rr], y[rr], gap, rng)
            r3, _ = discover(Z, y, gap, rng, 10, 90)
            rows.append(dict(part='S', rep=rep, cap=cap if cap < 10**6 else 0, n_stream=len(y), gap_share=ig.mean(), gap_rej=R[ig].mean(), contam=(~ig[R]).mean(),
                             recall=o['recall'], cprec=o['cprec'], recall_random=r2['recall'], recall_whole=r3['recall']))
        print('S', rep, round(time.time() - t0), flush=True); pd.DataFrame(rows).to_csv(D + 'results3_S.csv', index=False)
print('done')
