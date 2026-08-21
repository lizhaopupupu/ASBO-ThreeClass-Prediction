# -*- coding: utf-8 -*-
"""Compute confusion matrices for train / tune / external using the locked pipeline.
Train-set matrix is computed on the ORIGINAL (non-SMOTE) training data.
Saves all three matrices + accuracies to cm_all.json for the figure script.
"""
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import confusion_matrix, accuracy_score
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

sc = StandardScaler().fit(Xtr)
Xtr_s, Xtu_s, Xex_s = sc.transform(Xtr), sc.transform(Xtu), sc.transform(Xex)
Xtr_sm, ytr_sm = SMOTE(random_state=RNG).fit_resample(Xtr_s, ytr)

en_cv = LogisticRegressionCV(penalty='elasticnet', solver='saga', l1_ratios=[0.5],
                             Cs=10, cv=5, max_iter=5000, scoring='f1_macro',
                             random_state=RNG, n_jobs=-1).fit(Xtr_sm, ytr_sm)
sel_mask = np.abs(en_cv.coef_).max(axis=0) > 1e-6

clf = LogisticRegression(max_iter=5000, random_state=RNG).fit(Xtr_sm[:, sel_mask], ytr_sm)

out = {}
for name, X, y in [('train', Xtr_s[:, sel_mask], ytr),
                   ('tune',  Xtu_s[:, sel_mask], ytu),
                   ('external', Xex_s[:, sel_mask], yex)]:
    pred = clf.predict(X)
    cm = confusion_matrix(y, pred).tolist()
    out[name] = {'cm': cm, 'n': int(len(y)), 'accuracy': round(float(accuracy_score(y, pred)), 4)}
    print(name, 'n=%d acc=%.4f' % (len(y), accuracy_score(y, pred)))
    print(np.array(cm))

with open('cm_all.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print('saved cm_all.json')
