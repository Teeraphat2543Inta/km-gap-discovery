import os, sys, time, json, subprocess, numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, normalized_mutual_info_score
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
B = 'https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/'
tr = pd.read_csv(B + 'train.csv'); te = pd.read_csv(B + 'test.csv')
intents = sorted(tr.category.unique()); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device', dev, torch.cuda.device_count(), flush=True)
REPS = 15; GS = [5, 10, 20]; ALPHAS = [0.05, 0.10, 0.20]
out = {}
def disc(Z, y, gap, rng, kmin=4, kmax=40):
    n = len(Z); best = (-1, None, None)
    for k in range(kmin, min(kmax, n // 5) + 1, 3):
        lab = KMeans(k, n_init=3, random_state=int(rng.integers(1e9))).fit_predict(Z)
        s = silhouette_score(Z, lab, sample_size=min(n, 1500), random_state=0)
        if s > best[0]: best = (s, k, lab)
    s, k, lab = best; found = {}
    for g in gap:
        idx = np.where(y == g)[0]
        if len(idx) == 0: continue
        found[g] = any(((y[lab == c] == g).mean() >= .5) and ((lab[idx] == c).mean() >= .3) for c in np.unique(lab[idx]))
    good = 0
    for c in range(k):
        v, cn = np.unique(y[lab == c], return_counts=True)
        good += int(v[cn.argmax()] in gap and cn.max() / (lab == c).sum() >= .5)
    return dict(recall=float(np.mean(list(found.values()))), cprec=good / k, K=k, lab=lab)
rows = []
for name in ['BAAI/bge-m3', 'sentence-transformers/all-MiniLM-L6-v2']:
    t0 = time.time(); enc = SentenceTransformer(name, device=dev)
    if dev == 'cuda': enc.half()
    Etr = enc.encode(tr.text.tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    Ete = enc.encode(te.text.tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    Enames = enc.encode([i.replace('_', ' ') for i in intents], normalize_embeddings=True)
    np.save(f'/kaggle/working/Ete_{name.split("/")[-1]}.npy', Ete)
    print(name, 'embedded', round(time.time() - t0), flush=True)
    y = te.category.values
    for g in GS:
        for rep in range(REPS):
            rng = np.random.default_rng(1000 * g + rep)
            gap = set(rng.choice(intents, g, replace=False)); cov = [i for i in intents if i not in gap]
            ic = np.where(tr.category.isin(cov).values)[0]; rng.shuffle(ic)
            nc = int(.2 * len(ic)); cal, fit = ic[:nc], ic[nc:]
            clf = LogisticRegression(C=20, max_iter=300).fit(Etr[fit], tr.category.values[fit])
            sc_cal = clf.predict_proba(Etr[cal]).max(1); P = clf.predict_proba(Ete); sc = P.max(1)
            ig = np.isin(y, list(gap)); acc = (clf.classes_[P.argmax(1)][~ig] == y[~ig]).mean()
            for a in ALPHAS:
                tau = np.quantile(sc_cal, a); R = sc < tau
                if R.sum() < 30: continue
                o = disc(Ete[R], y[R], gap, rng)
                rr = rng.choice(len(y), R.sum(), replace=False); r2 = disc(Ete[rr], y[rr], gap, rng)
                rows.append(dict(enc=name, g=g, rep=rep, alpha=a, method='fallback+cluster', recall=o['recall'], cprec=o['cprec'], K=o['K'],
                                 gap_reject=R[ig].mean(), cov_reject=R[~ig].mean(), contam=(~ig[R]).mean(), n_pool=int(R.sum()), acc_cov=acc))
                rows.append(dict(enc=name, g=g, rep=rep, alpha=a, method='random-pool+cluster', recall=r2['recall'], cprec=r2['cprec'], K=r2['K'],
                                 gap_reject=np.nan, cov_reject=np.nan, contam=(~ig[rr]).mean(), n_pool=int(R.sum()), acc_cov=acc))
            o = disc(Ete, y, gap, rng, 10, 90)
            rows.append(dict(enc=name, g=g, rep=rep, alpha=np.nan, method='all-log+cluster', recall=o['recall'], cprec=o['cprec'], K=o['K'],
                             gap_reject=np.nan, cov_reject=np.nan, contam=(~ig).mean(), n_pool=len(y), acc_cov=acc))
        print(name, 'g', g, 'done', round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv('/kaggle/working/results_emb.csv', index=False)
    if 'bge' in name: ENC, ENAMES = enc, Enames
R = pd.DataFrame(rows); R.to_csv('/kaggle/working/results_emb.csv', index=False)
print('=== RESULTS_EMB_CSV_BEGIN'); print(R.round(4).to_csv(index=False)); print('=== RESULTS_EMB_CSV_END', flush=True)
# ---------- LLM labelling of discovered clusters (g=10, alpha=.10, bge-m3) ----------
from transformers import AutoTokenizer, AutoModelForCausalLM
LM = 'Qwen/Qwen2.5-7B-Instruct' if torch.cuda.device_count() >= 2 else 'Qwen/Qwen2.5-3B-Instruct'
tok = AutoTokenizer.from_pretrained(LM)
lm = AutoModelForCausalLM.from_pretrained(LM, torch_dtype=torch.float16, device_map='auto'); lm.eval()
def ask(msgs, n=24):
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt').to(lm.device)
    with torch.no_grad(): o = lm.generate(ids, max_new_tokens=n, do_sample=False)
    return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip().split('\n')[0]
from sklearn.feature_extraction.text import TfidfVectorizer
Ete = np.load('/kaggle/working/Ete_bge-m3.npy'); y = te.category.values; Etr = ENC.encode(tr.text.tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
lrows = []; t0 = time.time()
for rep in range(8):
    rng = np.random.default_rng(1000 * 10 + rep)
    gap = set(rng.choice(intents, 10, replace=False)); cov = [i for i in intents if i not in gap]
    ic = np.where(tr.category.isin(cov).values)[0]; rng.shuffle(ic); nc = int(.2 * len(ic)); cal, fit = ic[:nc], ic[nc:]
    clf = LogisticRegression(C=20, max_iter=300).fit(Etr[fit], tr.category.values[fit])
    tau = np.quantile(clf.predict_proba(Etr[cal]).max(1), .10); Rm = clf.predict_proba(Ete).max(1) < tau
    Z, yy, txt = Ete[Rm], y[Rm], te.text.values[Rm]
    o = disc(Z, yy, gap, rng); lab = o['lab']
    for c in np.unique(lab):
        m = np.where(lab == c)[0]
        if len(m) < 8: continue
        v, cn = np.unique(yy[m], return_counts=True); maj = v[cn.argmax()]; pur = cn.max() / len(m)
        cen = Z[m].mean(0); near = m[np.argsort(-(Z[m] @ cen))[:12]]
        q = '\n'.join('- ' + txt[i] for i in near)
        llm = ask([{'role': 'system', 'content': 'You name customer-support intents for a banking FAQ.'},
                   {'role': 'user', 'content': 'These customer questions come from one group:\n' + q + '\n\nGive a 2-5 word snake_case intent name that covers them. Output only the name.'}]).replace(' ', '_').lower()
        tf = TfidfVectorizer(ngram_range=(1, 2), stop_words='english').fit(txt); kw = '_'.join(np.array(tf.get_feature_names_out())[np.argsort(-np.asarray(tf.transform([' '.join(txt[m])]).todense())[0])[:3]])
        ev = ENC.encode([llm.replace('_', ' '), kw.replace('_', ' ')], normalize_embeddings=True)
        sims = ev @ ENAMES.T
        lrows.append(dict(rep=rep, cluster_size=len(m), purity=pur, majority=maj, is_gap=bool(maj in gap), llm=llm, kw=kw,
                          llm_top1=intents[sims[0].argmax()], kw_top1=intents[sims[1].argmax()],
                          llm_hit=bool(intents[sims[0].argmax()] == maj), kw_hit=bool(intents[sims[1].argmax()] == maj),
                          llm_sim=float(sims[0][intents.index(maj)]), kw_sim=float(sims[1][intents.index(maj)])))
    print('label rep', rep, round(time.time() - t0), flush=True)
L = pd.DataFrame(lrows); L.to_csv('/kaggle/working/labels.csv', index=False)
print('=== LABELS_CSV_BEGIN'); print(L.round(4).to_csv(index=False)); print('=== LABELS_CSV_END', 'LM', LM, flush=True)
