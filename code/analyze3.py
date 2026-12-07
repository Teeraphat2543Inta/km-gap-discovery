import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score
D = os.path.dirname(os.path.abspath(__file__)) + '/'
rng = np.random.default_rng(11)
def ci(x):
    x = np.asarray(pd.Series(x).dropna()); b = [rng.choice(x, len(x)).mean() for _ in range(4000)]
    return f'{x.mean():.3f} [{np.percentile(b,2.5):.3f},{np.percentile(b,97.5):.3f}] n={len(x)}'
out = {}
if os.path.exists(D + 'results3_H.csv'):
    H = pd.read_csv(D + 'results3_H.csv'); print('== H (HWU)');
    for c in ['recall', 'recall_random', 'recall_whole', 'cprec', 'contam', 'cov_rej', 'gap_rej']: print(c, ci(H[c]))
    for c in ['recall_random', 'recall_whole']: print('paired recall - ', c, ci(H.recall - H[c]))
if os.path.exists(D + 'results3_Q.csv'):
    Q = pd.read_csv(D + 'results3_Q.csv'); print('== Q (bot quality)')
    print(Q.groupby('frac')[['n_fit', 'acc_cov', 'cov_rej', 'gap_rej', 'contam', 'recall', 'cprec', 'recall_random']].mean().round(3))
    for fr, s in Q.groupby('frac'): print(fr, 'recall', ci(s.recall), 'paired-vs-random', ci(s.recall - s.recall_random))
if os.path.exists(D + 'results3_P.csv'):
    P = pd.read_csv(D + 'results3_P.csv'); print('== P (per-gap detectability)', len(P), 'gap instances; found rate', P.found.mean().round(3))
    feats = ['n_pool', 'rej_rate', 'sim_nn', 'coh']; X = P[feats].copy(); X['n_pool'] = np.log1p(X.n_pool); Xs = (X - X.mean()) / X.std()
    for fs in (feats, ['n_pool'], ['rej_rate'], ['sim_nn'], ['coh'], ['sim_nn', 'coh'], ['sim_nn', 'coh', 'rej_rate']):
        p = cross_val_predict(LogisticRegression(max_iter=1000), Xs[fs], P.found, cv=GroupKFold(5), groups=P.rep, method='predict_proba')[:, 1]
        print('CV AUC (grouped by gap set)', fs, round(roc_auc_score(P.found, p), 3))
    m = LogisticRegression(max_iter=1000).fit(Xs, P.found); print('standardised coefs', dict(zip(feats, m.coef_[0].round(2))))
    print(P[feats + ['found']].corr().round(2)['found'])
if os.path.exists(D + 'results3_N.csv'):
    N = pd.read_csv(D + 'results3_N.csv'); print('== N (noise filters)')
    print(N.groupby(['noise', 'variant'])[['recall', 'cprec', 'oos_share', 'gap_keep', 'cov_rej', 'pool']].mean().round(3))
    b = N[N.variant == 'baseline'].set_index(['noise', 'rep']).recall
    for v in ['density-filter', 'far-filter', 'far+density']:
        o = N[N.variant == v].set_index(['noise', 'rep']).recall
        for nz in (0.0, 0.1, 0.2):
            try: print(v, 'minus baseline noise', nz, ci((o - b).xs(nz, level=0).dropna()))
            except Exception as e: pass
