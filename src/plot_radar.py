# -*- coding: utf-8 -*-
"""Compute radar metrics (fusion vs clinical-only for NRI) and redraw Fig 4a radar, Nature grade.
Axes (7): Accuracy, Macro F1, 1-Brier, NRI (normalized), DCA NB (theta=0.3), External accuracy, Cohen's kappa.
NRI: multiclass categorical NRI of fusion vs Model A = mean_k[dSens] + mean_k[dSpec]; normalized as (NRI+2)/4.
"""
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.feature_selection import SelectFromModel as SFM
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score, brier_score_loss)
from imblearn.over_sampling import SMOTE

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans'],
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.size': 7,
    'axes.linewidth': 0.8, 'legend.frameon': False, 'figure.facecolor': 'white',
})
PASTEL = {'soft': '#B4C0E4', 'mid': '#7884B4', 'dark': '#484878'}

RNG = 42
df = pd.read_excel('00_combined.xlsx')
CLIN = ['年龄','最高体温（℃）','WBC计数','血小板','Hb','中性粒细胞数','淋巴细胞数',
        'C反应蛋白','降钙素原','Na+','K+','Ca2+','Cl-','葡萄糖','凝血酶时间',
        '凝血酶原时间','部分凝血活酶时间','纤维蛋白原','性别编码']
ALL = CLIN + ['rad_score', 'dl_score']
tr = df[df.dataset == 'train']; tu = df[df.dataset == 'tune']; ex = df[df.dataset == 'external']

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

print('training fusion + clinical-only ...')
fus = train_model(ALL); modA = train_model(CLIN)

def pred(model, d, feats):
    clf, fs, sc = model
    X, y = d[feats].values, d['label'].values
    p = clf.predict_proba(fs.transform(sc.transform(X)))
    return y, p, p.argmax(1)

def net_benefit(y, p, pt):
    nbs = []
    for c in range(3):
        yb = (y == c).astype(int); ph = (p[:, c] >= pt).astype(int)
        tp = ((yb == 1) & (ph == 1)).sum(); fp = ((yb == 0) & (ph == 1)).sum()
        nbs.append(tp / len(y) - fp / len(y) * pt / (1 - pt))
    return float(np.mean(nbs))

def sens_spec(y, yhat):
    ss = []
    for c in range(3):
        tp = ((y == c) & (yhat == c)).sum(); fn = ((y == c) & (yhat != c)).sum()
        fp = ((y != c) & (yhat == c)).sum(); tn = ((y != c) & (yhat != c)).sum()
        ss.append((tp / (tp + fn), tn / (tn + fp)))
    return ss

data = {}
for key, d in [('train', tr), ('tune', tu), ('external', ex)]:
    y, pf, yf = pred(fus, d, ALL)
    _, pa, ya = pred(modA, d, CLIN)
    acc = accuracy_score(y, yf)
    f1 = f1_score(y, yf, average='macro')
    kap = cohen_kappa_score(y, yf)
    brier = float(np.mean([brier_score_loss((y == c).astype(int), pf[:, c]) for c in range(3)]))
    nb = net_benefit(y, pf, 0.3)
    sf, sa = sens_spec(y, yf), sens_spec(y, ya)
    nri = float(np.mean([sf[c][0] - sa[c][0] for c in range(3)]) +
                np.mean([sf[c][1] - sa[c][1] for c in range(3)]))
    data[key] = {'n': int(len(y)), 'Accuracy': acc, 'Macro F1': f1, '1 - Brier': 1 - brier,
                 'NRI (normalized)': (nri + 2) / 4, 'DCA NB (theta=0.3)': nb,
                 'Cohen_kappa': kap, 'NRI_raw': nri}
    print(key, {k: round(v, 3) for k, v in data[key].items() if k != 'n'})

json.dump(data, open('radar_data.json', 'w'), indent=2)

# ---------- plot ----------
AXES = ['Accuracy', 'Macro F1', '1 \u2212 Brier', 'NRI\n(normalized)', 'DCA NB\n(\u03b8 = 0.3)',
        'External\naccuracy', "Cohen's \u03ba"]
KEYS = ['Accuracy', 'Macro F1', '1 - Brier', 'NRI (normalized)', 'DCA NB (theta=0.3)',
        '_ext_acc', 'Cohen_kappa']
ext_acc = data['external']['Accuracy']
SETS = [('train', 'Training', PASTEL['mid']), ('tune', 'Internal tuning', '#9A4D8E'),
        ('external', 'External validation', PASTEL['dark'])]
ang = np.linspace(0, 2 * np.pi, 7, endpoint=False)

fig = plt.figure(figsize=(7.2, 2.9))
for i, (key, title, color) in enumerate(SETS):
    ax = fig.add_subplot(1, 3, i + 1, projection='polar')
    vals = [data[key][k] if k != '_ext_acc' else ext_acc for k in KEYS]
    v = vals + vals[:1]; a = np.concatenate([ang, ang[:1]])
    ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)
    ax.plot(a, v, color=color, lw=1.3, marker='o', ms=3, mfc='white', mew=1.0, mec=color)
    ax.fill(a, v, color=color, alpha=0.18)
    for ai, vi in zip(ang, vals):
        ax.annotate(f'{vi:.3f}', (ai, vi), textcoords='offset points', xytext=(0, 5),
                    ha='center', fontsize=5.2, color=color)
    ax.set_xticks(ang); ax.set_xticklabels(AXES, fontsize=5.6)
    ax.set_rlabel_position(15)
    ax.set_ylim(0, 1.12); ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=5, color='#767676')
    ax.tick_params(pad=1)
    ax.grid(lw=0.5, color='#DDDDDD')
    ax.spines['polar'].set_color('#CCCCCC')
    ax.set_title(f"{title} (n = {data[key]['n']:,})", fontsize=7.5, pad=12)
    ax.text(-0.18, 1.10, 'abc'[i], transform=ax.transAxes, fontsize=9, fontweight='bold')
fig.tight_layout()
OUT = Path('nature_figs')
for ext, kw in [('.svg', {}), ('.pdf', {}), ('.tiff', {'dpi': 600}), ('.png', {'dpi': 300})]:
    fig.savefig(OUT / f'Fig4a_Radar{ext}', bbox_inches='tight', **kw)
print('Fig4a_Radar done')
