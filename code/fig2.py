import pandas as pd, numpy as np, matplotlib, matplotlib.ticker; matplotlib.use('Agg'); import matplotlib.pyplot as plt
rng=np.random.default_rng(3)
def ci(x):
    x=np.asarray(x.dropna()); b=[rng.choice(x,len(x)).mean() for _ in range(3000)]; return x.mean(),np.percentile(b,2.5),np.percentile(b,97.5)
d=pd.read_csv('results2.csv')
fig,ax=plt.subplots(1,3,figsize=(11,3.3))
v=d[d.exp=='volume']; xs=[3,5,10,20,40]; m=[ci(v[v.variant.astype(int)==n].recall) for n in xs]
ax[0].errorbar(xs,[a[0] for a in m],yerr=[[a[0]-a[1] for a in m],[a[2]-a[0] for a in m]],marker='o',color='#1b6ca8',capsize=3)
ax[0].set_xscale('log'); ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax[0].set_xticks(xs); ax[0].set_xticklabels(xs); ax[0].axhline(.5,ls=':',c='gray'); ax[0].set_ylim(0,1)
ax[0].set_xlabel('queries per gap intent in the log'); ax[0].set_ylabel('gap-intent recall'); ax[0].set_title('(a) minimum detectable gap volume',fontsize=9)
s=d[(d.exp=='score')&(d.variant=='maxprob')]
lab=[('banking77',0.0,'Banking77\n0%'),('clinc150',0.0,'CLINC150\n0%'),('clinc150',0.1,'CLINC150\n+10% OOS'),('clinc150',0.2,'CLINC150\n+20% OOS')]
m=[ci(s[(s.ds==a)&(s.noise==b)].recall) for a,b,_ in lab]
ax[1].bar(range(4),[a[0] for a in m],yerr=[[a[0]-a[1] for a in m],[a[2]-a[0] for a in m]],color=['#1b6ca8','#1b6ca8','#d4742c','#d4742c'],capsize=3)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels([l[2] for l in lab],fontsize=7); ax[1].set_ylim(0,1); ax[1].set_ylabel('gap-intent recall')
ax[1].set_title('(b) effect of out-of-scope noise',fontsize=9)
vals=[0.092,0.154,0.096]; ax[2].bar(range(3),vals,color=['#1b6ca8','#999999','#1b6ca8']); ax[2].axhline(.10,ls='--',c='k',lw=1)
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(['Banking77\nheld-out train','CLINC150\nheld-out train','CLINC150\nvalidation split'],fontsize=7)
ax[2].set_ylabel('covered queries rejected'); ax[2].set_ylim(0,.2); ax[2].set_title('(c) coverage vs. target 0.10',fontsize=9)
plt.tight_layout(); plt.savefig('fig_depth.pdf'); plt.savefig('fig_depth.png',dpi=140)
