import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INK = '#1a1d21'; ORANGE = '#e8590c'; BLUE = '#1c5d99'
PAPER = '#f1f2ee'; LINE = '#d8dbd2'

df = pd.read_csv(os.path.join(BASE_DIR, 'model_comparison_olap.csv'),
                 sep=None, engine='python')
best_i = df['F1-Score (macro)'].idxmax()

metrics = ['Accuracy', 'Precision (macro)', 'Recall (macro)',
           'F1-Score (macro)', 'ROC-AUC (ovr)']

fig, axes = plt.subplots(1, 2, figsize=(17, 6),
                         gridspec_kw={'width_ratios': [3, 2]})
fig.patch.set_facecolor(PAPER)

x = np.arange(len(df))
w = 0.16
for i, m in enumerate(metrics):
    axes[0].bar(x + (i - 2) * w, df[m], w, label=m,
                color=ORANGE if m == 'F1-Score (macro)' else BLUE,
                alpha=0.40 + 0.15 * i, edgecolor=INK)
axes[0].set_xticks(x)
axes[0].set_xticklabels(df['Model'], rotation=18, ha='right')
axes[0].set_ylim(0, 1.05)
axes[0].set_title('Метрики моделей', fontweight='bold', color=INK)
axes[0].legend(fontsize=8, ncol=2)
axes[0].grid(axis='y', color=LINE)
axes[0].set_facecolor('#ffffff')

d = df.sort_values('F1-Score (macro)', ascending=True)
cols = [ORANGE if idx == best_i else BLUE for idx in d.index]
axes[1].barh(d['Model'], d['F1-Score (macro)'], color=cols, edgecolor=INK)
axes[1].set_xlim(0, 1)
axes[1].set_title('F1-macro · лидер выделен', fontweight='bold', color=INK)
axes[1].grid(axis='x', color=LINE)
axes[1].set_facecolor('#ffffff')

plt.tight_layout()
out = os.path.join(BASE_DIR, 'model_comparison.png')
plt.savefig(out, dpi=300, bbox_inches='tight')
print('✅ Сохранено:', out)