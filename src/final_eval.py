# -*- coding: utf-8 -*-
"""
Final evaluation: ElasticNet FS + Multinomial LR (locked pipeline)
- Fusion model (21 feats): tune + external full metrics, bootstrap CIs, DCA net benefit
- Ablation A/B/C/D on external with bootstrap delta vs Model A
- Recompute Table 1 lab/age rows from 00_combined.xlsx
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (roc_auc_score, confusion_matrix, f1_score,
                             cohen_kappa_score, brier_score_loss)
from imblearn.over_sampling import SMOTE

RNG = 42
df = pd.read_excel('00_combined.xlsx')
CLIN = ['年龄','最高体温（℃）','WBC计数','血小板','Hb','中性粒细胞数','淋巴细胞数',
        'C反应蛋白','降钙素原','Na+','K+','Ca2+','Cl-','葡萄糖','凝血酶时间',
        '凝血酶原时间','部分凝血活酶时间','纤维蛋白原','性别编码']
ALL = CLIN + ['rad_score','dl_score']
SUBSETS = {'A_clinical': CLIN, 'B_clin_rad': CLIN+['rad_score'],
           'C_clin_dl': CLIN+['dl_score'], 'D_fusion': ALL}

tr = df[df.dataset=='train']; tu = df[df.dataset=='tune']; ex = df[df.dataset=='external']

def train_eval(feats):
    Xtr, ytr = tr[feats].values, tr['label'].values
    Xtu, ytu = tu[feats].values, tu['label'].values
    Xex, yex = ex[feats].values, ex['label'].values
    sc = StandardScaler().fit(Xtr)
    Xsm, ysm = SMOTE(random_state=RNG).fit_resample(sc.transform(Xtr), ytr)
    fs_cv = LogisticRegressionCV(penalty='elasticnet', solver='saga', l1_ratios=[0.5],
                                 Cs=10, cv=5, max_iter=5000, scoring='f1_macro',
                                 random_state=RNG, n_jobs=-1).fit(Xsm, ysm)
    from sklearn.feature_selection import SelectFromModel as SFM
    fs = SFM(fs_cv, threshold=1e-6, prefit=True)
    Xsm_f = fs.transform(Xsm)
    clf = LogisticRegression(max_iter=5000, random_state=RNG).fit(Xsm_f, ysm)
    n_sel = Xsm_f.shape[1]
    return clf, fs, sc, n_sel, (Xtu, ytu), (Xex, yex)

def predict(clf, fs, sc, X):
    return clf.predict_proba(fs.transform(sc.transform(X)))

def macro_auc(y, p): return roc_auc_score(y, p, multi_class='ovr', average='macro')

def full_metrics(y, p):
    pred = p.argmax(1); cm = confusion_matrix(y, pred)
    out = {'macro_AUC': macro_auc(y, p),
           'macro_F1': f1_score(y, pred, average='macro'),
           'kappa': cohen_kappa_score(y, pred)}
    for c in range(3):
        tp = cm[c,c]; fn = cm[c,:].sum()-tp; fp = cm[:,c].sum()-tp; tn = cm.sum()-tp-fn-fp
        out[f'C{c}'] = dict(
            AUC=roc_auc_score((y==c).astype(int), p[:,c]),
            sens=tp/(tp+fn)*100, spec=tn/(tn+fp)*100,
            PPV=tp/(tp+fp)*100 if tp+fp else np.nan,
            NPV=tn/(tn+fn)*100 if tn+fn else np.nan,
            F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,
            Brier=brier_score_loss((y==c).astype(int), p[:,c]),
            FP=int(fp), FN=int(fn), TP=int(tp), TN=int(tn))
    return out, cm

def boot_auc_ci(y, p, c=None, n=1000):
    rng = np.random.default_rng(RNG); vals=[]; N=len(y)
    for _ in range(n):
        i = rng.integers(0, N, N)
        if c is None:
            if len(np.unique(y[i]))<3: continue
            vals.append(macro_auc(y[i], p[i]))
        else:
            if len(np.unique((y[i]==c).astype(int)))<2: continue
            vals.append(roc_auc_score((y[i]==c).astype(int), p[i,c]))
    return np.percentile(vals,[2.5,97.5])

def net_benefit(y, p, pt):
    nbs=[]
    for c in range(3):
        yb=(y==c).astype(int); ph=(p[:,c]>=pt).astype(int)
        tp=((yb==1)&(ph==1)).sum(); fp=((yb==0)&(ph==1)).sum()
        nbs.append(tp/len(y) - fp/len(y)*pt/(1-pt))
    return float(np.mean(nbs))

print('=== training ablation models ===')
models={}
for name, feats in SUBSETS.items():
    clf, fs, sc, n_sel, tune_set, ex_set = train_eval(feats)
    models[name]=(clf, fs, sc)
    p_tu = predict(clf, fs, sc, tune_set[0])
    p_ex = predict(clf, fs, sc, ex_set[0])
    m_tu,_ = full_metrics(tune_set[1], p_tu)
    m_ex, cm = full_metrics(ex_set[1], p_ex)
    print(f'{name}: feats_in={len(feats)} sel={n_sel} | tune macroAUC={m_tu["macro_AUC"]:.3f} '
          f'| ext macroAUC={m_ex["macro_AUC"]:.3f} macroF1={m_ex["macro_F1"]:.3f} kappa={m_ex["kappa"]:.3f}')

# --- fusion full external report ---
clf, fs, sc = models['D_fusion']
yex = ex['label'].values
p_ex = predict(clf, fs, sc, ex[ALL].values)
m_ex, cm_ex = full_metrics(yex, p_ex)
p_tu = predict(clf, fs, sc, tu[ALL].values)
m_tu,_ = full_metrics(tu['label'].values, p_tu)

print('\n=== FUSION external (Table 2) ===')
print('confusion matrix:\n', cm_ex)
lo,hi = boot_auc_ci(yex, p_ex)
print(f'macro-AUC {m_ex["macro_AUC"]:.3f} (95% CI {lo:.3f}-{hi:.3f})')
for c in range(3):
    l,h = boot_auc_ci(yex, p_ex, c)
    d = m_ex[f'C{c}']
    print(f'Class{c}: AUC {d["AUC"]:.3f} ({l:.3f}-{h:.3f}) sens {d["sens"]:.1f} spec {d["spec"]:.1f} '
          f'PPV {d["PPV"]:.1f} NPV {d["NPV"]:.1f} F1 {d["F1"]:.3f} Brier {d["Brier"]:.3f}')
print(f'tune macro-AUC {m_tu["macro_AUC"]:.3f} | gap {m_tu["macro_AUC"]-m_ex["macro_AUC"]:.3f}')

# --- ablation deltas vs A (Table 4) ---
print('\n=== Ablation external (Table 4), delta vs Model A, bootstrap 1000 ===')
rng = np.random.default_rng(RNG); N=len(yex)
pA = predict(*models['A_clinical'], ex[CLIN].values)
res={}
for name in SUBSETS:
    feats = SUBSETS[name]
    p = predict(*models[name], ex[feats].values)
    m,_ = full_metrics(yex, p)
    res[name]=(m,p)
    if name=='A_clinical':
        print(f'{name}: c-index {m["macro_AUC"]:.3f} macroF1 {m["macro_F1"]:.3f} kappa {m["kappa"]:.3f} (reference)')
        continue
    deltas=[]
    for _ in range(1000):
        i = rng.integers(0,N,N)
        if len(np.unique(yex[i]))<3: continue
        deltas.append(macro_auc(yex[i], p[i]) - macro_auc(yex[i], pA[i]))
    deltas=np.array(deltas); lo,hi=np.percentile(deltas,[2.5,97.5])
    pv = 2*min((deltas<=0).mean(), (deltas>0).mean())
    print(f'{name}: c-index {m["macro_AUC"]:.3f} macroF1 {m["macro_F1"]:.3f} kappa {m["kappa"]:.3f} '
          f'| delta {deltas.mean():.3f} ({lo:.3f}-{hi:.3f}) p={pv:.4f}')

# --- DCA ---
print('\n=== DCA macro net benefit (fusion / Model A) ===')
for pt in [0.1,0.2,0.3,0.5,0.7,0.9]:
    print(f'pt={pt}: fusion {net_benefit(yex,p_ex,pt):.3f} | ModelA {net_benefit(yex,pA,pt):.3f}')

# --- Table 1 labs recompute ---
print('\n=== Table 1 recompute (age + labs) ===')
for col,label in [('年龄','Age'),('Hb','HB'),('WBC计数','WBC'),('C反应蛋白','CRP'),('血小板','PLT')]:
    groups=[g[col].dropna().values for _,g in df.groupby('dataset')]
    order=['train','tune','external']
    groups=[df[df.dataset==d][col].dropna().values for d in order]
    means=' | '.join(f'{g.mean():.2f} ({g.std():.2f})' for g in groups)
    normal=all(stats.shapiro(g[:500])[1]>0.05 for g in groups)
    p = stats.f_oneway(*groups)[1] if normal else stats.kruskal(*groups)[1]
    print(f'{label}: {means} | p={p:.3f} ({"ANOVA" if normal else "Kruskal"})')
