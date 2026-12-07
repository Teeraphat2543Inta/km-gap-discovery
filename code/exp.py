"""KM-gap discovery from chatbot fallbacks: simulation on Banking77 (CC BY 4.0).
A KM gap = intents the bot has no answer for. We hide g intents, train the bot on the rest,
calibrate a conformal fallback threshold on covered intents, cluster the rejected queries
and measure how many hidden intents are recovered. Everything is simulated; no company data."""
import sys, json, time, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, normalized_mutual_info_score
from sklearn.preprocessing import normalize
from scipy.sparse import hstack

D = __import__('os').path.dirname(__import__('os').path.abspath(__file__)) + '/'
tr = pd.read_csv(D+'train.csv'); te = pd.read_csv(D+'test.csv')
intents = sorted(tr.category.unique()); assert len(intents) == 77
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
GS = [5, 10, 20]; ALPHAS = [0.05, 0.10, 0.20]

wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
cv = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True, min_df=2)
alltext = pd.concat([tr.text, te.text])
wv.fit(alltext); cv.fit(alltext)
def feat(t): return hstack([wv.transform(t), cv.transform(t)]).tocsr()
Xtr, Xte = feat(tr.text), feat(te.text)

def discover(Z, y_true, gap_set, rng, kmin=4, kmax=40):
    """cluster Z, pick K by silhouette; return per-gap-intent discovery + cluster stats"""
    n = Z.shape[0]
    if n < 30: return None
    best = (-1, None, None)
    for k in range(kmin, min(kmax, n // 5) + 1, 3):
        km = KMeans(k, n_init=3, random_state=int(rng.integers(1e9))).fit(Z)
        s = silhouette_score(Z, km.labels_, sample_size=min(n, 1500), random_state=0)
        if s > best[0]: best = (s, k, km.labels_)
    s, k, lab = best
    found = {}
    for g in gap_set:
        idx = np.where(y_true == g)[0]
        if len(idx) == 0: continue
        ok = False
        for c in np.unique(lab[idx]):
            m = lab == c
            pur = (y_true[m] == g).mean(); cov = (lab[idx] == c).mean()
            if pur >= 0.5 and cov >= 0.3: ok = True
        found[g] = ok
    # cluster precision: fraction of clusters whose majority intent is a gap intent AND purity>=.5
    good = 0
    for c in range(k):
        m = lab == c
        if m.sum() == 0: continue
        vals, cnt = np.unique(y_true[m], return_counts=True)
        if vals[cnt.argmax()] in gap_set and cnt.max() / m.sum() >= 0.5: good += 1
    # volume-ranking quality: Spearman between cluster size and true hidden volume of the intent it captures
    return dict(recall=np.mean(list(found.values())), cluster_prec=good / k, K=k, sil=s,
                nmi=normalized_mutual_info_score(y_true, lab))

rows = []
t0 = time.time()
for g in GS:
    for rep in range(REPS):
        rng = np.random.default_rng(1000 * g + rep)
        gap = list(rng.choice(intents, g, replace=False)); gap_set = set(gap)
        cov = [i for i in intents if i not in gap_set]
        is_cov_tr = tr.category.isin(cov).values
        idx_c = np.where(is_cov_tr)[0]; rng.shuffle(idx_c)
        ncal = int(0.2 * len(idx_c)); cal, fit = idx_c[:ncal], idx_c[ncal:]
        clf = LogisticRegression(C=20, max_iter=200).fit(Xtr[fit], tr.category.values[fit])
        sc_cal = clf.predict_proba(Xtr[cal]).max(1)
        P = clf.predict_proba(Xte); sc = P.max(1)
        y = te.category.values; is_gap = np.isin(y, gap)
        # sanity: closed-set accuracy on covered test queries
        acc_cov = (clf.classes_[P.argmax(1)][~is_gap] == y[~is_gap]).mean()
        Zall = normalize(TruncatedSVD(100, random_state=0).fit_transform(Xte))
        for a in ALPHAS:
            tau = np.quantile(sc_cal, a)       # conformal-style: <=a of covered calibration queries rejected
            R = sc < tau
            if R.sum() < 30: continue
            Z = normalize(TruncatedSVD(100, random_state=0).fit_transform(Xte[R]))
            out = discover(Z, y[R], gap_set, rng)
            if out is None: continue
            # baselines at same alpha
            rr = rng.choice(len(y), R.sum(), replace=False)
            Zr = normalize(TruncatedSVD(100, random_state=0).fit_transform(Xte[rr]))
            rnd = discover(Zr, y[rr], gap_set, rng)
            rows.append(dict(g=g, rep=rep, alpha=a, method='fallback+cluster', acc_cov=acc_cov,
                             gap_reject=R[is_gap].mean(), cov_reject=R[~is_gap].mean(),
                             contam=(~is_gap[R]).mean(), n_pool=int(R.sum()), **out))
            rows.append(dict(g=g, rep=rep, alpha=a, method='random-pool+cluster', acc_cov=acc_cov,
                             gap_reject=np.nan, cov_reject=np.nan, contam=(~is_gap[rr]).mean(),
                             n_pool=int(R.sum()), **rnd))
        # unfiltered whole-log clustering (no bot signal) -- one run per rep
        out = discover(Zall, y, gap_set, rng, kmin=10, kmax=90)
        rows.append(dict(g=g, rep=rep, alpha=np.nan, method='all-log+cluster', acc_cov=acc_cov,
                         gap_reject=np.nan, cov_reject=np.nan, contam=(~is_gap).mean(),
                         n_pool=len(y), **out))
        print(g, rep, round(time.time() - t0), flush=True)
        pd.DataFrame(rows).to_csv(D + 'results.csv', index=False)
print('done')
