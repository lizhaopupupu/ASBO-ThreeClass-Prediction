# -*- coding: utf-8 -*-
"""Compute all data needed to redraw Figures 3a/3b/3c, 4c, 4d-g with the locked pipeline.
Outputs: fig_data.npz (arrays) + fig_data.json (scalars) + screening_top15.csv
"""
import warnings; warnings.filterwarnings('ignore')
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.feature_selection import SelectFromModel as SFM
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss, accuracy_score
from sklearn.calibration import calibration_curve
from imblearn.over_sampling import SMOTE

RNG = 42
df = pd.read_excel('00_combined.xlsx')
CLIN = ['年龄','最高体温（℃）','WBC计数','血小板','Hb','中性粒细胞数','淋巴细胞数',
        'C反应蛋白','降钙素原','Na+','K+','Ca2+','Cl-','葡萄糖','凝血酶时间',
        '凝血酶原时间','部分凝血活酶时间','纤维蛋白原','性别编码']
ALL = CLIN + ['rad_score','dl_score']
SUBSETS = {'A_clinical': CLIN, 'B_clin_rad': CLIN+['rad_score'],
           'C_clin_dl': CLIN+['dl_score'], 'D_fusion': ALL}
DISP = {'rad_score':'Rad Score','dl_score':'DL Score','年龄':'Age','最高体温（℃）':'Temp',
        'WBC计数':'WBC','血小板':'PLT','Hb':'Hb','中性粒细胞数':'NEUT','淋巴细胞数':'LYMPH',
        'C反应蛋白':'CRP','降钙素原':'PCT','Na+':'Na+','K+':'K+','Ca2+':'Ca2+','Cl-':'Cl-',
        '葡萄糖':'GLU','凝血酶时间':'TT','凝血酶原时间':'PT','部分凝血活酶时间':'APTT',
        '纤维蛋白原':'FIB','性别编码':'Sex'}

tr = df[df.dataset=='train']; tu = df[df.dataset=='tune']; ex = df[df.dataset=='external']

def train_model(feats):
    Xtr, ytr = tr[feats].values, tr['label'].values
    sc = StandardScaler().fit(Xtr)
    Xsm, ysm = SMOTE(random_state=RNG).fit_resample(sc.transform(Xtr), ytr)
    cv = LogisticRegressionCV(penalty='elasticnet', solver='saga', l1_ratios=[0.5],
                              Cs=10, cv=5, max_iter=5000, scoring='f1_macro',
                              random_state=RNG, n_jobs=-1).fit(Xsm, ysm)
    fs = SFM(cv, threshold=1e-6, prefit=True)
    clf = LogisticRegression(max_iter=5000, random_state=RNG).fit(fs.transform(Xsm), ysm)
    return clf, fs, sc

def macro_auc(y, p): return roc_auc_score(y, p, multi_class='ovr', average='macro')

print('training 4 ablation models ...')
models = {n: train_model(f) for n, f in SUBSETS.items()}

out = {'ablation': {}, 'fusion': {}}
npz = {}

# --- ablation: macro-AUC per model per set ---
for n, (clf, fs, sc) in models.items():
    feats = SUBSETS[n]
    row = {}
    for setname, d in [('train', tr), ('tune', tu), ('external', ex)]:
        X, y = d[feats].values, d['label'].values
        p = clf.predict_proba(fs.transform(sc.transform(X)))
        row[setname] = round(float(macro_auc(y, p)), 4)
    out['ablation'][n] = row
    print(n, row)

# --- fusion: ROC + calibration + SHAP ---
clf, fs, sc = models['D_fusion']
sel = fs.get_support()
sel_names = [f for f, m in zip(ALL, sel) if m]
out['fusion']['selected_features'] = [DISP[f] for f in sel_names]
for setname, d in [('train', tr), ('tune', tu), ('external', ex)]:
    X, y = d[ALL].values, d['label'].values
    p = clf.predict_proba(fs.transform(sc.transform(X)))
    out['fusion'][setname] = {'n': int(len(y)),
                              'macro_AUC': round(float(macro_auc(y, p)), 4),
                              'mean_brier': round(float(np.mean([
                                  brier_score_loss((y==c).astype(int), p[:,c]) for c in range(3)])), 4),
                              'accuracy': round(float(accuracy_score(y, p.argmax(1))), 4)}
    for c in range(3):
        yb = (y == c).astype(int)
        fpr, tpr, _ = roc_curve(yb, p[:, c])
        npz[f'roc_{setname}_c{c}_fpr'] = fpr
        npz[f'roc_{setname}_c{c}_tpr'] = tpr
        out['fusion'][setname][f'auc_c{c}'] = round(float(roc_auc_score(yb, p[:, c])), 4)
        prob_true, prob_pred = calibration_curve(yb, p[:, c], n_bins=10, strategy='quantile')
        npz[f'cal_{setname}_c{c}_true'] = prob_true
        npz[f'cal_{setname}_c{c}_pred'] = prob_pred
        out['fusion'][setname][f'brier_c{c}'] = round(float(brier_score_loss(yb, p[:, c])), 4)
    # linear SHAP: phi[k,i,j] = coef[k,j] * (x[i,j] - mean_train[j])  (standardized, selected feats)
    Xs = fs.transform(sc.transform(X))
    Xtr_s = fs.transform(sc.transform(tr[ALL].values))
    mu = Xtr_s.mean(axis=0)
    phi = np.einsum('kj,ij->kij', clf.coef_, Xs - mu)   # (3, n, n_feat)
    if setname in ('tune', 'external'):
        npz[f'shap_{setname}_phi'] = phi
        npz[f'shap_{setname}_x'] = Xs
        npz[f'feat_names'] = np.array([DISP[f] for f in sel_names])
        # importance = mean |phi|
        imp = np.abs(phi).mean(axis=1)  # (3, n_feat)
        npz[f'shap_{setname}_imp'] = imp

# --- screening: top-15 by avg score, add external macro-AUC ---
scr = pd.read_csv('screen_results.csv')
scr = scr[pd.to_numeric(scr['score'], errors='coerce').notna()].copy()
scr['score'] = scr['score'].astype(float)
top15 = scr.sort_values('score', ascending=False).head(15).reset_index(drop=True)
print('\ntop-15 screening rows; refitting for external AUC ...')

import importlib.util
spec = importlib.util.spec_from_file_location('s', 'screen_300.py')
# reuse make_fs/make_clf by exec of the function defs only
import types, sklearn
src = open('screen_300.py', encoding='utf-8').read()
mod = types.ModuleType('s')
exec(src.split('def macro_auc')[0].split("done = set()")[0], mod.__dict__)

Xtr_raw, ytr = tr[ALL].values, tr['label'].values
sc2 = StandardScaler().fit(Xtr_raw)
Xsm2, ysm2 = SMOTE(random_state=RNG).fit_resample(sc2.transform(Xtr_raw), ytr)
Xex_s = sc2.transform(ex[ALL].values); yex = ex['label'].values
ext_aucs = []
for _, r in top15.iterrows():
    fsx = mod.make_fs(r['fs'])
    if fsx is None:
        Xsm_f, Xex_f = Xsm2, Xex_s
    else:
        Xsm_f = fsx.fit_transform(Xsm2, ysm2); Xex_f = fsx.transform(Xex_s)
    c = mod.make_clf(r['clf']).fit(Xsm_f, ysm2)
    ext_aucs.append(round(float(macro_auc(yex, c.predict_proba(Xex_f))), 4))
    print(r['fs'], r['clf'], '->', ext_aucs[-1])
top15['auc_external'] = ext_aucs
top15.to_csv('screening_top15.csv', index=False)
scr.to_csv('screening_full.csv', index=False)

np.savez('fig_data.npz', **npz)
with open('fig_data.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print('\nsaved fig_data.npz / fig_data.json / screening_top15.csv / screening_full.csv')
