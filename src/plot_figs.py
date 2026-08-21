# -*- coding: utf-8 -*-
"""Redraw severe-conflict figures with re-run data:
Fig3a screening heatmap+top15 | Fig3b ROC | Fig3c calibration | Fig4c ablation
Fig4d-g SHAP beeswarm + importance (tune/external)
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from daimon_runtime import setup_plot
setup_plot()

D = np.load('fig_data.npz')
J = json.load(open('fig_data.json', encoding='utf-8'))
CLS = ['Class 0: Conservative', 'Class 1: Surgery (No Resection)', 'Class 2: Surgery (With Resection)']
COLORS = ['#1f77b4', '#d62728', '#2ca02c']
SETS = [('train', 'Training Set'), ('tune', 'Internal Tuning Set'), ('external', 'External Validation')]

# ---------- Fig 3a: screening heatmap + top-15 ----------
scr = pd.read_csv('screening_full.csv')
scr = scr[pd.to_numeric(scr['score'], errors='coerce').notna()].copy()
for c in ['auc_train', 'auc_tune', 'score']:
    scr[c] = scr[c].astype(float)
scr = scr.sort_values('score', ascending=False).reset_index(drop=True)
top15 = pd.read_csv('screening_top15.csv')

fig = plt.figure(figsize=(14, 15), dpi=150)
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.35], wspace=0.05)
axh = fig.add_subplot(gs[0])
hm = scr[['auc_train', 'auc_tune']].values
sns.heatmap(hm, cmap='YlGn', vmin=0.55, vmax=1.0, ax=axh, cbar=True,
            xticklabels=['train_c_index', 'val_c_index'], yticklabels=False,
            cbar_kws={'shrink': 0.35, 'pad': 0.02})
axh.set_yticks(np.arange(len(scr)) + 0.5)
axh.set_yticklabels([f'{r.fs} | {r.clf}' for r in scr.itertuples()], fontsize=3.2)
axh.set_title(f'Pipeline Screening — {len(scr)} FS × classifier combinations', fontsize=12, pad=8)

axt = fig.add_subplot(gs[1]); axt.axis('off')
axt.set_title('Top 15 Pipelines (ranked by avg of train & tuning c-index)', fontsize=12, pad=8)
cols = ['rank', 'feature_selection', 'ml_algorithm', 'train_c_index', 'val_c_index', 'avg_c_index', 'test_c_index']
cell = []
for i, r in enumerate(top15.itertuples(), 1):
    cell.append([i, r.fs, r.clf, f'{r.auc_train:.4f}', f'{r.auc_tune:.4f}',
                 f'{r.score:.5f}', f'{r.auc_external:.4f}'])
tab = axt.table(cellText=cell, colLabels=cols, loc='top', cellLoc='center')
tab.auto_set_font_size(False); tab.set_fontsize(8.5); tab.scale(1, 1.55)
for (r, c), t in tab.get_celld().items():
    t.set_edgecolor('#cccccc')
    if r == 0:
        t.set_facecolor('#2c7fb8' if c < 3 else '#7fcdbb'); t.set_text_props(color='white', weight='bold')
    elif c >= 3:
        v = float(t.get_text().get_text())
        t.set_facecolor(plt.cm.YlGn((v - 0.55) / 0.45))
axt.set_xlim(0, 1); axt.set_ylim(1, 0)
fig.suptitle('Figure 3a — Machine-Learning Pipeline Screening (re-run)', fontsize=14)
fig.savefig('Fig3a_Screening_new.png', bbox_inches='tight'); plt.close(fig)
print('Fig3a done')

# ---------- Fig 3b: ROC ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=200)
for ax, (key, title) in zip(axes, SETS):
    info = J['fusion'][key]
    for c in range(3):
        ax.plot(D[f'roc_{key}_c{c}_fpr'], D[f'roc_{key}_c{c}_tpr'], color=COLORS[c], lw=2,
                label=f"Class {c} (AUC={info[f'auc_c{c}']:.3f})")
    ax.plot([0, 1], [0, 1], ls='--', color='grey', lw=1)
    ax.set_title(f"{title}\nMacro AUC = {info['macro_AUC']:.3f}", fontsize=12)
    ax.set_xlabel('1 - Specificity'); ax.set_ylabel('Sensitivity' if key == 'train' else '')
    ax.legend(loc='lower right', fontsize=9)
fig.suptitle('ROC Curves — Fusion Model', fontsize=14, y=1.03)
fig.tight_layout()
fig.savefig('Fig3b_ROC_new.png', bbox_inches='tight'); plt.close(fig)
print('Fig3b done')

# ---------- Fig 3c: calibration ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=200)
for ax, (key, title) in zip(axes, SETS):
    info = J['fusion'][key]
    ax.plot([0, 1], [0, 1], ls='--', color='grey', lw=1)
    for c in range(3):
        ax.plot(D[f'cal_{key}_c{c}_pred'], D[f'cal_{key}_c{c}_true'], color=COLORS[c],
                lw=1.8, marker='o', ms=4, label=f"Class {c} (Brier={info[f'brier_c{c}']:.3f})")
    ax.set_title(f"{title}\nMean Brier = {info['mean_brier']:.3f}", fontsize=12)
    ax.set_xlabel('Predicted Probability'); ax.set_ylabel('Observed Probability' if key == 'train' else '')
    ax.legend(loc='upper left', fontsize=9)
fig.suptitle('Calibration Curves — Fusion Model', fontsize=14, y=1.03)
fig.tight_layout()
fig.savefig('Fig3c_Calibration_new.png', bbox_inches='tight'); plt.close(fig)
print('Fig3c done')

# ---------- Fig 4c: ablation ----------
order = [('A_clinical', 'Clinical\nOnly'), ('B_clin_rad', 'Clinical\n+ Rad'),
         ('C_clin_dl', 'Clinical\n+ DL'), ('D_fusion', 'Clinical\n+ DL + Rad')]
fig, ax = plt.subplots(figsize=(8.5, 5), dpi=200)
x = np.arange(4); w = 0.26
set_style = [('train', 'Training', '#9ecae1', ''), ('tune', 'Internal Tuning', '#6baed6', '//'),
             ('external', 'External Validation', '#08519c', '..')]
for si, (key, lab, color, hatch) in enumerate(set_style):
    vals = [J['ablation'][m][key] for m, _ in order]
    bars = ax.bar(x + (si - 1) * w, vals, w, label=lab, color=color, hatch=hatch, edgecolor='white')
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f'{v:.3f}', ha='center', fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in order], fontsize=10)
ax.set_ylabel('Macro AUC (C-index)')
ax.set_ylim(0.70, 1.0)
ax.set_title('Ablation Experiment — C-index by Feature Modality', fontsize=13)
ax.legend(fontsize=9, loc='upper left')
fig.tight_layout()
fig.savefig('Fig4c_Ablation_new.png', bbox_inches='tight'); plt.close(fig)
print('Fig4c done')

# ---------- Fig 4d-g: SHAP ----------
feat_names = list(D['feat_names'])
def beeswarm_fig(key, setlabel, fname):
    phi = D[f'shap_{key}_phi']; Xs = D[f'shap_{key}_x']
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5), dpi=200)
    rng = np.random.default_rng(7)
    for c, ax in enumerate(axes):
        imp = np.abs(phi[c]).mean(axis=0)
        ordr = np.argsort(imp)  # bottom = lowest
        for row, j in enumerate(ordr):
            v = phi[c][:, j]
            fv = (Xs[:, j] - Xs[:, j].min()) / (np.ptp(Xs[:, j]) + 1e-12)
            # density-based spread
            order_idx = np.argsort(v)
            ys = np.zeros(len(v))
            nb = 30
            bins = np.linspace(v.min(), v.max() + 1e-9, nb)
            inds = np.digitize(v, bins)
            for b in np.unique(inds):
                mask = inds == b
                npts = mask.sum()
                ys[mask] = (np.arange(npts) - (npts - 1) / 2) * (0.7 / max(nb / 2, npts))
            ax.scatter(v, row + ys + rng.normal(0, 0.03, len(v)), c=fv, cmap='coolwarm',
                       vmin=0, vmax=1, s=7, alpha=0.75, edgecolors='none', rasterized=True)
        ax.set_yticks(range(len(ordr)))
        ax.set_yticklabels([feat_names[j] for j in ordr], fontsize=8)
        ax.axvline(0, color='grey', lw=0.8)
        ax.set_xlabel('SHAP value')
        ax.set_title(CLS[c], fontsize=11)
    sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(0, 1))
    cax = fig.add_axes([0.925, 0.18, 0.012, 0.62])
    cb = fig.colorbar(sm, cax=cax, ticks=[0, 0.5, 1])
    cb.ax.set_yticklabels(['Low', 'Feature value', 'High'], fontsize=9)
    fig.suptitle(f'SHAP Beeswarm — Fusion Model ({setlabel})', fontsize=14)
    fig.tight_layout(rect=[0, 0, 0.91, 0.94])
    fig.savefig(fname, bbox_inches='tight'); plt.close(fig)
    print(fname, 'done')

def importance_fig(key, setlabel, fname):
    imp = D[f'shap_{key}_imp']
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5), dpi=200)
    for c, ax in enumerate(axes):
        ordr = np.argsort(imp[c])[::-1]
        names = [feat_names[j] for j in ordr]
        vals = imp[c][ordr]
        colors = ['#08306b' if i == 0 else '#4292c6' if i == 1 else '#9ecae1' if i == 2 else '#c6dbef'
                  for i in range(len(vals))]
        ax.barh(range(len(vals)), vals, color=colors, edgecolor='white')
        ax.set_yticks(range(len(vals))); ax.set_yticklabels(names, fontsize=8)
        ax.invert_yaxis()
        for i in range(min(4, len(vals))):
            ax.text(vals[i] + vals.max() * 0.01, i, f'{vals[i]:.2f}', va='center', fontsize=8)
        ax.set_xlabel('Mean |SHAP value|')
        ax.set_title(CLS[c], fontsize=11)
        ax.set_xlim(0, vals.max() * 1.15)
    fig.suptitle(f'SHAP Feature Importance — Fusion Model ({setlabel})', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fname, bbox_inches='tight'); plt.close(fig)
    print(fname, 'done')

beeswarm_fig('tune', 'Internal Tuning (n=725)', 'Fig4d_SHAP_Beeswarm_Tuning_new.png')
importance_fig('tune', 'Internal Tuning (n=725)', 'Fig4e_SHAP_Importance_Tuning_new.png')
beeswarm_fig('external', 'External Validation (n=841)', 'Fig4f_SHAP_Beeswarm_External_new.png')
importance_fig('external', 'External Validation (n=841)', 'Fig4g_SHAP_Importance_External_new.png')
