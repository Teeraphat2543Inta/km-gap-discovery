import json, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from scipy.sparse import hstack
D='./'; j=json.load(open('clinc.json')); f=lambda k:(np.array([x[0] for x in j[k]]),np.array([x[1] for x in j[k]]))
xtr,ytr=f('train'); xva,yva=f('val'); xte,yte=f('test')
wv=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True); cv=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),sublinear_tf=True,min_df=2)
allt=np.concatenate([xtr,xva,xte]); wv.fit(allt); cv.fit(allt)
F=lambda t: hstack([wv.transform(t),cv.transform(t)]).tocsr()
Xtr,Xva,Xte=F(xtr),F(xva),F(xte)
intents=sorted(set(ytr)-{'oos'}); out=[]
for rep in range(8):
    rng=np.random.default_rng(777+rep); gap=set(rng.choice(intents,15,replace=False)); cov=[i for i in intents if i not in gap]
    ic=np.where(np.isin(ytr,cov))[0]; rng.shuffle(ic); nc=int(.2*len(ic)); cal,fit=ic[:nc],ic[nc:]
    clf=SGDClassifier(loss='log_loss',alpha=2e-6,max_iter=40,tol=None,random_state=rep).fit(Xtr[fit],ytr[fit])
    sc=lambda X: clf.predict_proba(X).max(1)
    mv=np.isin(yva,cov); mt=np.isin(yte,cov)
    s_cal_train=sc(Xtr[cal]); s_val=sc(Xva[mv]); s_te=sc(Xte[mt]); s_fit=sc(Xtr[fit[:3000]])
    r={}
    for name,s in [('heldout-train',s_cal_train),('val',s_val)]:
        tau=np.quantile(s,.10); r[name]=(s_te<tau).mean()
    # also: mean score by split
    r['mean_score']=[s_cal_train.mean(),s_val.mean(),s_te.mean()]
    out.append(r)
print('cov-rej on test, calibrated on held-out TRAIN:',np.mean([o['heldout-train'] for o in out]).round(3))
print('cov-rej on test, calibrated on VAL           :',np.mean([o['val'] for o in out]).round(3), '+-', np.std([o['val'] for o in out]).round(3))
print('mean max-prob heldout-train / val / test:',np.mean([o['mean_score'] for o in out],0).round(3))
