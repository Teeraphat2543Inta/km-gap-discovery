import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = __import__('os').path.dirname(__import__('os').path.abspath(__file__)) + '/'
d = pd.read_csv(D + 'results.csv')
rng = np.random.default_rng(0)
def ci(x):
    x = np.asarray(x.dropna()); b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), len(x)
rows = []
for (g, m, a), s in d.groupby(['g', 'method', 'alpha'], dropna=False):
    r = ci(s.recall); p = ci(s.cluster_prec); gr = ci(s.gap_reject); ct = ci(s.contam)
    rows.append(dict(g=g, method=m, alpha=a, n=r[3], recall=r[0], r_lo=r[1], r_hi=r[2],
                     cprec=p[0], gap_reject=gr[0], contam=ct[0], pool=s.n_pool.mean(), K=s.K.mean()))
T = pd.DataFrame(rows); T.to_csv(D + 'summary.csv', index=False)
pd.set_option('display.width', 200); print(T.round(3).to_string())
# paired differences fallback(alpha=.10) - random pool / all-log, per (g,rep)
f = d[(d.method == 'fallback+cluster') & (d.alpha == 0.10)].set_index(['g', 'rep']).recall
for m in ['random-pool+cluster', 'all-log+cluster']:
    o = d[(d.method == m) & ((d.alpha == 0.10) | d.alpha.isna())].set_index(['g', 'rep']).recall
    diff = (f - o).dropna()
    for g in sorted(set(diff.index.get_level_values(0))):
        x = diff.xs(g, level=0).values
        b = [rng.choice(x, len(x)).mean() for _ in range(4000)]
        print(f'paired recall diff fallback-minus-{m} g={g}: {x.mean():.3f} [{np.percentile(b,2.5):.3f},{np.percentile(b,97.5):.3f}] n={len(x)}')
# figure
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
cols = {'fallback+cluster': '#1b6ca8', 'random-pool+cluster': '#999999', 'all-log+cluster': '#d4742c'}
lab = {'fallback+cluster': 'conformal fallback + clustering', 'random-pool+cluster': 'random pool, same size', 'all-log+cluster': 'whole log, no bot signal'}
gs = [5, 10, 20]
for m in cols:
    y = []; lo = []; hi = []
    for g in gs:
        s = T[(T.g == g) & (T.method == m) & ((T.alpha == 0.10) | T.alpha.isna())].iloc[0]
        y.append(s.recall); lo.append(s.recall - s.r_lo); hi.append(s.r_hi - s.recall)
    ax[0].errorbar(gs, y, yerr=[lo, hi], marker='o', color=cols[m], label=lab[m], capsize=3)
ax[0].set_xlabel('hidden KM-gap intents g'); ax[0].set_ylabel('gap-intent recall'); ax[0].set_xticks(gs)
ax[0].set_ylim(0, 1.02); ax[0].legend(fontsize=7, frameon=False); ax[0].set_title('(a) discovery recall, alpha=0.10', fontsize=9)
for g, mk in zip(gs, ['o', 's', '^']):
    s = T[(T.g == g) & (T.method == 'fallback+cluster')].sort_values('alpha')
    ax[1].plot(s.alpha, s.recall, marker=mk, color='#1b6ca8', label=f'g={g}', alpha=0.4 + 0.3 * gs.index(g))
ax[1].set_xlabel('false-fallback budget alpha (covered intents)'); ax[1].set_ylabel('gap-intent recall')
ax[1].set_ylim(0, 1.02); ax[1].legend(fontsize=7, frameon=False); ax[1].set_title('(b) effect of calibration budget', fontsize=9)
plt.tight_layout(); plt.savefig(D + 'fig_main.pdf'); plt.savefig(D + 'fig_main.png', dpi=150)
