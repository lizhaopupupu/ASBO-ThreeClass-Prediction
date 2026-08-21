# -*- coding: utf-8 -*-
"""
Re-run the locked pipeline: ElasticNet feature selection + Multinomial LR
Protocol mirrors manuscript Methods:
- features: 19 clinical + rad_score + dl_score
- z-score fitted on training set only
- SMOTE within training set only (no leakage)
- ElasticNet (saga, l1_ratio=0.5) embedded feature selection, C via 5-fold CV on train
- Multinomial logistic regression on selected features
- Evaluation on internal tuning set and external validation set
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (roc_auc_score, confusion_matrix, f1_score,
                             cohen_kappa_score, brier_score_loss, accuracy_score)
from imblearn.over_sampling import SMOTE

RNG = 42
df = pd.read_excel('00_combined.xlsx')
CLIN = ['年龄','最高体温（℃）','WBC计数','血小板','Hb','中性粒细胞数','淋巴细胞数',
        'C反应蛋白','降钙素原','Na+','K+','Ca2+','Cl-','葡萄糖','凝血酶时间',
        '凝血酶原时间','部分凝血活酶时间','纤维蛋白原','性别编码']
FEATS = CLIN + ['rad_score','dl_score']

tr = df[df.dataset=='train']; tu = df[df.dataset=='tune']; ex = df[df.dataset=='external']
Xtr, ytr = tr[FEATS].values, tr['label'].values
Xtu, ytu = tu[FEATS].values, tu['label'].values
Xex, yex = ex[FEATS].values, ex['label'].values

# 1) standardize (fit on train only)
sc = StandardScaler().fit(Xtr)
Xtr_s, Xtu_s, Xex_s = sc.transform(Xtr), sc.transform(Xtu), sc.transform(Xex)

# 2) SMOTE within training only
Xtr_sm, ytr_sm = SMOTE(random_state=RNG).fit_resample(Xtr_s, ytr)
print('after SMOTE:', pd.Series(ytr_sm).value_counts().sort_index().to_dict())

# 3) ElasticNet embedded feature selection (C by 5-fold CV on SMOTE-train)
en_cv = LogisticRegressionCV(penalty='elasticnet', solver='saga', l1_ratios=[0.5],
                             Cs=10, cv=5, max_iter=5000, scoring='f1_macro',
                             random_state=RNG, n_jobs=-1).fit(Xtr_sm, ytr_sm)
coef_abs = np.abs(en_cv.coef_).max(axis=0)
sel_mask = coef_abs > 1e-6
selected = [f for f, m in zip(FEATS, sel_mask) if m]
print('best C:', en_cv.C_[0], '| selected features (%d):' % len(selected), selected)

# 4) multinomial LR on selected features
Xs_tr = Xtr_sm[:, sel_mask]; Xs_tu = Xtu_s[:, sel_mask]; Xs_ex = Xex_s[:, sel_mask]
clf = LogisticRegression(max_iter=5000, random_state=RNG).fit(Xs_tr, ytr_sm)

def evaluate(X, y, name):
    proba = clf.predict_proba(X)
    pred = clf.predict(X)
    out = {'set': name}
    aucs = []
    for c in range(3):
        a = roc_auc_score((y == c).astype(int), proba[:, c])
        aucs.append(a)
        out[f'AUC_class{c}'] = round(a, 3)
    out['macro_AUC'] = round(np.mean(aucs), 3)
    out['accuracy'] = round(accuracy_score(y, pred), 3)
    out['macro_F1'] = round(f1_score(y, pred, average='macro'), 3)
    out['kappa'] = round(cohen_kappa_score(y, pred), 3)
    cm = confusion_matrix(y, pred)
    for c in range(3):
        tp = cm[c, c]; fn = cm[c, :].sum() - tp; fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        out[f'C{c}_sens'] = round(tp / (tp + fn) * 100, 1)
        out[f'C{c}_spec'] = round(tn / (tn + fp) * 100, 1)
        out[f'C{c}_PPV'] = round(tp / (tp + fp) * 100, 1) if tp + fp else np.nan
        out[f'C{c}_NPV'] = round(tn / (tn + fn) * 100, 1) if tn + fn else np.nan
        out[f'C{c}_F1'] = round(2 * tp / (2 * tp + fp + fn), 3) if 2*tp+fp+fn else np.nan
        out[f'C{c}_Brier'] = round(brier_score_loss((y == c).astype(int), proba[:, c]), 3)
        out[f'C{c}_FP'] = int(fp); out[f'C{c}_FN'] = int(fn)
    return out, cm

res_tu, cm_tu = evaluate(Xs_tu, ytu, 'tune')
res_ex, cm_ex = evaluate(Xs_ex, yex, 'external')

# bootstrap 95% CI for external macro-AUC
rng = np.random.default_rng(RNG)
proba_ex = clf.predict_proba(Xs_ex)
boots = []
n = len(yex)
for _ in range(1000):
    idx = rng.integers(0, n, n)
    if len(np.unique(yex[idx])) < 3:
        continue
    aucs = [roc_auc_score((yex[idx] == c).astype(int), proba_ex[idx, c]) for c in range(3)]
    boots.append(np.mean(aucs))
lo, hi = np.percentile(boots, [2.5, 97.5])
res_ex['macro_AUC_CI'] = f'({lo:.3f}\u2013{hi:.3f})'
res_ex['c_index_gap_vs_tune'] = round(res_tu['macro_AUC'] - res_ex['macro_AUC'], 3)

res = pd.DataFrame([res_tu, res_ex]).T
print('\n===== RESULTS =====')
print(res.to_string())
print('\nConfusion matrix (external):\n', cm_ex)
print('Confusion matrix (tune):\n', cm_tu)

with pd.ExcelWriter('reanalysis_results.xlsx') as w:
    res.to_excel(w, sheet_name='metrics')
    pd.DataFrame(cm_ex, index=['true0','true1','true2'],
                 columns=['pred0','pred1','pred2']).to_excel(w, sheet_name='cm_external')
    pd.DataFrame(cm_tu, index=['true0','true1','true2'],
                 columns=['pred0','pred1','pred2']).to_excel(w, sheet_name='cm_tune')
    pd.DataFrame({'feature': FEATS, 'selected': sel_mask,
                  'max_abs_coef': coef_abs.round(4)}).to_excel(w, sheet_name='features', index=False)
print('\nsaved reanalysis_results.xlsx')
