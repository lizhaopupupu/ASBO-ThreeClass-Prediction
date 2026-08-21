# -*- coding: utf-8 -*-
"""Nature-grade redraw of all conflict figures (Python/matplotlib, nature-figure standard).
Export per figure: .svg (primary, editable text) + .pdf + .tiff (600 dpi) + .png (300 dpi, preview).
Data: fig_data.npz / fig_data.json / screening_full.csv / screening_top15.csv / cm_all.json
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

# ---- MANDATORY font + SVG rules (nature-figure standard) ----
mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans'],
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'font.size': 7,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'axes.linewidth': 0.8,
    'legend.frameon': False,
    'axes.grid': False,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
    'axes.titlesize': 7.5,
    'axes.labelsize': 7,
    'figure.facecolor': 'white',
})

PALETTE = {'blue_main': '#0F4D92', 'blue_secondary': '#3775BA', 'red_strong': '#B64342',
           'teal': '#42949E', 'violet': '#9A4D8E', 'neutral_light': '#CFCECE',
           'neutral_mid': '#767676', 'neutral_dark': '#4D4D4D'}
PASTEL = {'soft': '#B4C0E4', 'mid': '#7884B4', 'dark': '#484878'}

CLASS_COLORS = [PALETTE['blue_main'], PALETTE['teal'], PALETTE['red_strong']]
CLASS_SHORT = ['Class 0', 'Class 1', 'Class 2']
CLASS_NAMES = ['Conservative', 'Surgery, no resection', 'Surgery with resection']
SETS = [('train', 'Training'), ('tune', 'Internal tuning'), ('external', 'External validation')]
EXT_CI = {'macro': (0.886, 0.921), 0: (0.891, 0.934), 1: (0.766, 0.844), 2: (0.986, 0.996)}

OUT = Path('nature_figs'); OUT.mkdir(exist_ok=True)
D = np.load('fig_data.npz')
J = json.load(open('fig_data.json', encoding='utf-8'))

def save_pub(fig, name, dpi=600):
    for ext, kw in [('.svg', {}), ('.pdf', {}), ('.tiff', {'dpi': dpi}), ('.png', {'dpi': 300})]:
        fig.savefig(OUT / f'{name}{ext}', bbox_inches='tight', **kw)
    plt.close(fig)
    print(name, 'done')

def panel_label(ax, label):
    ax.text(-0.14, 1.04, label, transform=ax.transAxes, fontsize=9,
            fontweight='bold', va='bottom', ha='left')

# ============ Fig 3b — ROC (quantitative grid, 3 panels) ============
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
for i, (ax, (key, title)) in enumerate(zip(axes, SETS)):
    info = J['fusion'][key]
    for c in range(3):
        lab = f"Class {c} (AUC = {info[f'auc_c{c}']:.3f}"
        lab += f", 95% CI {EXT_CI[c][0]:.3f}\u2013{EXT_CI[c][1]:.3f})" if key == 'external' else ')'
        ax.plot(D[f'roc_{key}_c{c}_fpr'], D[f'roc_{key}_c{c}_tpr'],
                color=CLASS_COLORS[c], lw=1.2, label=lab)
    ax.plot([0, 1], [0, 1], ls=':', color=PALETTE['neutral_mid'], lw=0.8)
    ax.set_title(f"{title} (n = {info['n']:,})\nMacro AUC = {info['macro_AUC']:.3f}" +
                 (f" (95% CI {EXT_CI['macro'][0]:.3f}\u2013{EXT_CI['macro'][1]:.3f})" if key == 'external' else ''))
    ax.set_xlabel('1 \u2212 Specificity')
    if i == 0: ax.set_ylabel('Sensitivity')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(loc='lower right', fontsize=5.6, handlelength=1.4)
    panel_label(ax, 'abc'[i])
fig.tight_layout()
save_pub(fig, 'Fig3b_ROC')

# ============ Fig 3c — Calibration ============
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
for i, (ax, (key, title)) in enumerate(zip(axes, SETS)):
    info = J['fusion'][key]
    ax.plot([0, 1], [0, 1], ls=':', color=PALETTE['neutral_mid'], lw=0.8)
    for c in range(3):
        ax.plot(D[f'cal_{key}_c{c}_pred'], D[f'cal_{key}_c{c}_true'], color=CLASS_COLORS[c],
                lw=1.2, marker='o', ms=2.5, label=f"Class {c} (Brier = {info[f'brier_c{c}']:.3f})")
    ax.set_title(f"{title} (n = {info['n']:,})\nMean Brier = {info['mean_brier']:.3f}")
    ax.set_xlabel('Predicted probability')
    if i == 0: ax.set_ylabel('Observed probability')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(loc='upper left', fontsize=5.6, handlelength=1.4)
    panel_label(ax, 'abc'[i])
fig.tight_layout()
save_pub(fig, 'Fig3c_Calibration')

# ============ Fig 4c — Ablation (hero bar panel) ============
order = [('A_clinical', 'Clinical\nonly'), ('B_clin_rad', 'Clinical\n+ Rad-score'),
         ('C_clin_dl', 'Clinical\n+ DL-score'), ('D_fusion', 'Fusion\n(DL + Rad)')]
fig, ax = plt.subplots(figsize=(4.6, 2.8))
x = np.arange(4); w = 0.26
for si, (key, lab, color) in enumerate([('train', 'Training', PASTEL['soft']),
                                        ('tune', 'Internal tuning', PASTEL['mid']),
                                        ('external', 'External validation', PASTEL['dark'])]):
    vals = [J['ablation'][m][key] for m, _ in order]
    bars = ax.bar(x + (si - 1) * w, vals, w, label=lab, color=color, edgecolor='white', linewidth=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f'{v:.3f}', ha='center', fontsize=5.4,
                color=PALETTE['neutral_dark'])
ax.set_xticks(x); ax.set_xticklabels([l for _, l in order], fontsize=6.5)
ax.set_ylabel('Macro-average AUC (c-index)')
ax.set_ylim(0.70, 1.02)
ax.legend(fontsize=6, loc='upper left', handlelength=1.2)
fig.tight_layout()
save_pub(fig, 'Fig4c_Ablation')

# ============ Fig — Confusion matrices ============
cm_all = json.load(open('cm_all.json', encoding='utf-8'))
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
short = ['Conservative', 'Surgery,\nno resection', 'Surgery\nwith resection']
for i, (ax, (key, title)) in enumerate(zip(axes, SETS)):
    cm = np.array(cm_all[key]['cm'], dtype=float)
    n, acc = cm_all[key]['n'], cm_all[key]['accuracy']
    row_pct = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=cm.max())
    for r in range(3):
        for c in range(3):
            ax.text(c, r, f'{int(cm[r, c])}\n({row_pct[r, c]*100:.1f}%)', ha='center', va='center',
                    fontsize=6.2, color='white' if cm[r, c] > 0.55 * cm.max() else PALETTE['neutral_dark'])
    ax.set_xticks(range(3)); ax.set_xticklabels(short, fontsize=6)
    ax.set_yticks(range(3)); ax.set_yticklabels(short, fontsize=6)
    ax.set_title(f"{title} (n = {n:,})")
    ax.set_xlabel(f'Predicted class\nAccuracy = {acc*100:.1f}%')
    if i == 0: ax.set_ylabel('True class')
    for s in ax.spines.values(): s.set_visible(False)
    panel_label(ax, 'abc'[i])
fig.tight_layout()
save_pub(fig, 'Fig_ConfusionMatrix')

# ============ Fig 4d-g — SHAP ============
feat_names = list(D['feat_names'])
def beeswarm(key, setlabel, name):
    phi, Xs = D[f'shap_{key}_phi'], D[f'shap_{key}_x']
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1))
    for c, ax in enumerate(axes):
        imp = np.abs(phi[c]).mean(axis=0)
        ordr = np.argsort(imp)
        for row, j in enumerate(ordr):
            v = phi[c][:, j]
            fv = (Xs[:, j] - Xs[:, j].min()) / (np.ptp(Xs[:, j]) + 1e-12)
            ys = np.zeros(len(v)); nb = 30
            bins = np.linspace(v.min(), v.max() + 1e-9, nb)
            inds = np.digitize(v, bins)
            for b in np.unique(inds):
                m = inds == b; npts = m.sum()
                ys[m] = (np.arange(npts) - (npts - 1) / 2) * (0.7 / max(nb / 2, npts))
            ax.scatter(v, row + ys + rng.normal(0, 0.03, len(v)), c=fv, cmap='coolwarm',
                       vmin=0, vmax=1, s=2.2, alpha=0.8, edgecolors='none', rasterized=True)
        ax.set_yticks(range(len(ordr)))
        ax.set_yticklabels([feat_names[j] for j in ordr], fontsize=5.4)
        ax.axvline(0, color=PALETTE['neutral_mid'], lw=0.6)
        ax.set_xlabel('SHAP value')
        ax.set_title(f'{CLASS_SHORT[c]}: {CLASS_NAMES[c]}', fontsize=7)
        panel_label(ax, 'abc'[c])
    sm = mpl.cm.ScalarMappable(cmap='coolwarm', norm=mpl.colors.Normalize(0, 1))
    cax = fig.add_axes([0.93, 0.18, 0.010, 0.6])
    cb = fig.colorbar(sm, cax=cax, ticks=[0, 1])
    cb.ax.set_yticklabels(['Low', 'High'], fontsize=6)
    cb.set_label('Feature value', fontsize=6.5)
    fig.tight_layout(rect=[0, 0, 0.91, 1])
    save_pub(fig, name)

def importance(key, setlabel, name):
    imp = D[f'shap_{key}_imp']
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1))
    for c, ax in enumerate(axes):
        ordr = np.argsort(imp[c])[::-1]
        vals = imp[c][ordr]
        colors = [PASTEL['dark'] if i == 0 else PASTEL['mid'] if i == 1 else PASTEL['soft'] if i == 2
                  else PALETTE['neutral_light'] for i in range(len(vals))]
        ax.barh(range(len(vals)), vals, color=colors, edgecolor='white', linewidth=0.3, height=0.75)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels([feat_names[j] for j in ordr], fontsize=5.4)
        ax.invert_yaxis()
        for i in range(min(4, len(vals))):
            ax.text(vals[i] + vals.max() * 0.015, i, f'{vals[i]:.2f}', va='center', fontsize=5.4,
                    color=PALETTE['neutral_dark'])
        ax.set_xlabel('Mean |SHAP value|')
        ax.set_xlim(0, vals.max() * 1.16)
        ax.set_title(f'{CLASS_SHORT[c]}: {CLASS_NAMES[c]}', fontsize=7)
        panel_label(ax, 'abc'[c])
    fig.tight_layout()
    save_pub(fig, name)

beeswarm('tune', 'Internal tuning', 'Fig4d_SHAP_Beeswarm_Tuning')
importance('tune', 'Internal tuning', 'Fig4e_SHAP_Importance_Tuning')
beeswarm('external', 'External validation', 'Fig4f_SHAP_Beeswarm_External')
importance('external', 'External validation', 'Fig4g_SHAP_Importance_External')

# ============ Fig 3a — Screening heatmap + top-15 table ============
scr = pd.read_csv('screening_full.csv')
scr = scr[pd.to_numeric(scr['score'], errors='coerce').notna()].copy()
for c in ['auc_train', 'auc_tune', 'score']:
    scr[c] = scr[c].astype(float)
scr = scr.sort_values('score', ascending=False).reset_index(drop=True)
top15 = pd.read_csv('screening_top15.csv')

fig = plt.figure(figsize=(7.2, 6.4))
gs = fig.add_gridspec(1, 2, width_ratios=[0.9, 1.5], wspace=0.12)
axh = fig.add_subplot(gs[0])
hm = scr[['auc_train', 'auc_tune']].values
im = axh.imshow(hm, aspect='auto', cmap='YlGn', vmin=0.80, vmax=1.0)
axh.set_xticks([0, 1]); axh.set_xticklabels(['Training\nc-index', 'Tuning\nc-index'], fontsize=6.5)
axh.set_yticks([])
axh.set_ylabel(f'{len(scr)} pipelines (ranked by mean c-index)', fontsize=6.5)
cb = fig.colorbar(im, ax=axh, shrink=0.4, pad=0.03)
cb.ax.tick_params(labelsize=6)
panel_label(axh, 'a')

SHORT_FS = {'none': 'None', 'VarianceThreshold': 'VarThresh', 'SelectKBest_f': 'KBest (f)',
            'SelectKBest_mi': 'KBest (mi)', 'SelectPercentile': 'Percentile', 'RFE_LR': 'RFE (LR)',
            'RFE_RF': 'RFE (RF)', 'LASSO': 'LASSO', 'ElasticNet': 'ElasticNet',
            'RF_importance': 'RF importance', 'GB_importance': 'GB importance',
            'PCA10': 'PCA-10', 'PCA25': 'PCA-25', 'PCA50': 'PCA-50'}
SHORT_CLF = {'GradientBoosting': 'GradBoost', 'RandomForest': 'RandForest', 'ExtraTrees': 'ExtraTrees',
             'DecisionTree': 'DecTree', 'GaussianNB': 'GaussNB', 'SVM_linear': 'SVM (lin)',
             'SVM_RBF': 'SVM (RBF)', 'LogisticRegression': 'LogReg'}
axt = fig.add_subplot(gs[1]); axt.axis('off')
cols = ['Rank', 'Feature selection', 'Classifier', 'Train', 'Tuning', 'Mean', 'External']
cell = [[i, SHORT_FS.get(r.fs, r.fs), SHORT_CLF.get(r.clf, r.clf), f'{r.auc_train:.3f}',
         f'{r.auc_tune:.3f}', f'{r.score:.3f}', f'{r.auc_external:.3f}']
        for i, r in enumerate(top15.itertuples(), 1)]
tab = axt.table(cellText=cell, colLabels=cols, loc='center', cellLoc='center',
                colWidths=[0.07, 0.21, 0.17, 0.13, 0.13, 0.13, 0.14])
tab.auto_set_font_size(False); tab.set_fontsize(5.6); tab.scale(1, 1.45)
for (r, c), t in tab.get_celld().items():
    t.set_edgecolor('#DDDDDD'); t.set_linewidth(0.4)
    if r == 0:
        t.set_facecolor(PASTEL['dark']); t.set_text_props(color='white', fontweight='bold')
    elif c >= 3:
        try:
            t.set_facecolor(mpl.cm.YlGn(max(0.0, (float(t.get_text().get_text()) - 0.80) / 0.20)))
        except ValueError:
            pass
axt.set_title('Top 15 pipelines by mean c-index (training / tuning)', fontsize=7.5, pad=10)
panel_label(axt, 'b')
save_pub(fig, 'Fig3a_Screening')

print('ALL NATURE-GRADE FIGURES DONE ->', OUT)
