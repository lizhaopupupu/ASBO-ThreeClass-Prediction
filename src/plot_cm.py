# -*- coding: utf-8 -*-
"""Redraw Figure: Confusion Matrices - Fusion Model (three panels).
Style mirrors the original figure: Blues heatmap, count + row-% per cell,
accuracy under each panel. Data: locked pipeline re-run (train_cm.py -> cm_all.json).
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from daimon_runtime import setup_plot
setup_plot()

with open('cm_all.json', encoding='utf-8') as f:
    data = json.load(f)

panels = [
    ('train',    'Training Set'),
    ('tune',     'Internal Tuning Set'),
    ('external', 'External Validation Set'),
]
labels = ['Conservative', 'Surgery without\nresection', 'Surgery with\nresection']

fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), dpi=220)
for ax, (key, title) in zip(axes, panels):
    cm = np.array(data[key]['cm'], dtype=float)
    n, acc = data[key]['n'], data[key]['accuracy']
    row_pct = cm / cm.sum(axis=1, keepdims=True)
    annot = np.empty((3, 3), dtype=object)
    for i in range(3):
        for j in range(3):
            annot[i, j] = f'{int(cm[i, j])}\n({row_pct[i, j]*100:.1f}%)'
    sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', cbar=(key == 'external'),
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.5, linecolor='white', annot_kws={'size': 11},
                cbar_kws={'label': 'Number of patients'} if key == 'external' else None)
    # white text on dark cells for readability
    vmax = cm.max()
    for i in range(3):
        for j in range(3):
            t = ax.texts[i * 3 + j]
            if cm[i, j] > 0.55 * vmax:
                t.set_color('white')
    ax.set_title(f'{title} (n={n:,})', fontsize=13, pad=10)
    ax.set_xlabel(f'Predicted class\nAccuracy = {acc*100:.1f}%', fontsize=11)
    ax.set_ylabel('True class' if key == 'train' else '', fontsize=11)
    ax.tick_params(axis='x', labelsize=9.5, rotation=0)
    ax.tick_params(axis='y', labelsize=9.5, rotation=0)

fig.suptitle('Confusion Matrices — Fusion Model', fontsize=15, y=1.02)
fig.tight_layout()
fig.savefig('Fig_ConfusionMatrix_new.png', bbox_inches='tight')
print('saved Fig_ConfusionMatrix_new.png')
