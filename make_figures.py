"""Audit figures/tables for the DiE-Prompt pilot. Usage: python make_figures.py results [model ...]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

R = Path(sys.argv[1]); MODELS = sys.argv[2:] or ['qwen2', 'llama3']; FIG = R / 'audit_figures'; FIG.mkdir(exist_ok=True)
TASKS = ['ru2', 'ru5', 'emotion', 'ruecd', 'toxic']
ORDER = ['zero_shot', 'few_shot', 'retrieval_few_shot', 'calibrated_few_shot', 'chain_of_thought', 'self_consistency_3',
         'die_prompt', 'die_without_learned_fusion', 'fixed_error_questions', 'fixed_generic_questions', 'random_questions',
         'adaptive_unfiltered', 'seed_char_lr', 'full_gold_char_lr']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, GREY = '#257de0', '#f47230', '#b3b3b3'
SEQ = LinearSegmentedColormap.from_list('seq', ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'text.color': INK, 'figure.dpi': 110})

def load(name):
    d = pd.read_csv(R / f'all_{name}.csv'); d['model'] = d.run_path.str.split('/').str[1]; d['task'] = d.run_path.str.split('/').str[2]
    return d[d.model.isin(MODELS)]

t, ds, cmp = load('test_metrics'), load('downstream_metrics'), load('paired_comparisons')
models = [m for m in MODELS if m in set(t.model)]

# 1. heatmap of test macro-F1, one panel per model
fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 6.2), squeeze=False)
for ax, m in zip(axes[0], models):
    p = t[t.model == m].pivot_table(index='method', columns='task', values='macro_f1').reindex(ORDER)[TASKS]
    p['mean'] = p.mean(axis=1)
    ax.imshow(p.values, cmap=SEQ, vmin=0.25, vmax=0.95, aspect='auto')
    for (i, j), v in np.ndenumerate(p.values):
        ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8, color='#ffffff' if v > 0.68 else INK,
                fontweight='bold' if p.index[i] == 'die_prompt' else 'normal')
    ax.set_xticks(range(len(p.columns)), p.columns); ax.set_yticks(range(len(p)), p.index)
    ax.axvline(len(TASKS) - .5, color='#ffffff', lw=3); [ax.axhline(y, color='#ffffff', lw=2) for y in (5.5, 11.5)]
    ax.set_title(f'{m}: test macro-F1 (pilot, n=200/task)', loc='left', fontsize=10)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
fig.tight_layout(); fig.savefig(FIG / 'fig1_test_macro_f1_heatmap.png', dpi=200); plt.close(fig)

# 2. DiE minus each reference, paired bootstrap 95% CI; filled = Holm-McNemar p<.05
refs = ['zero_shot', 'few_shot', 'retrieval_few_shot', 'calibrated_few_shot', 'chain_of_thought', 'self_consistency_3', 'seed_char_lr',
        'die_without_learned_fusion', 'fixed_error_questions', 'fixed_generic_questions', 'random_questions', 'adaptive_unfiltered']
fig, axes = plt.subplots(len(models), len(TASKS), figsize=(15, 4.6 * len(models)), sharey=True, sharex=True, squeeze=False)
for r, m in enumerate(models):
    for c, task in enumerate(TASKS):
        ax = axes[r, c]; d = cmp[(cmp.model == m) & (cmp.task == task)].set_index('reference').reindex(refs)
        y = np.arange(len(refs))[::-1]; sig = d.mcnemar_holm_p.to_numpy() < .05
        ax.axvline(0, color=INK2, lw=1); ax.grid(axis='x', color=GRID, lw=.8); ax.set_axisbelow(True)
        ax.hlines(y, d.ci_low, d.ci_high, color=BLUE, lw=2)
        ax.scatter(d.delta_f1, y, s=36, color=np.where(sig, BLUE, '#ffffff'), edgecolor=BLUE, linewidth=1.5, zorder=3)
        ax.set_title(f'{m} / {task}', loc='left', fontsize=9)
        if c == 0: ax.set_yticks(y, refs)
        if r == len(models) - 1: ax.set_xlabel('Δ macro-F1 (DiE − reference)')
fig.text(.01, .005, 'Bars: paired bootstrap 95% CI (B=500). Filled dot: Holm-adjusted exact McNemar p<0.05 (within run). Hollow: not significant.', color=INK2, fontsize=8)
fig.tight_layout(rect=(0, .02, 1, 1)); fig.savefig(FIG / 'fig2_die_vs_baselines_ci.png', dpi=200); plt.close(fig)

# 3. CoT/self-consistency invalid output rate (parse failures, mostly 96-token truncation)
inv = t[t.method.isin(['chain_of_thought', 'self_consistency_3'])]
fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 3.4), squeeze=False, sharey=True)
for ax, m in zip(axes[0], models):
    p = inv[inv.model == m].pivot_table(index='task', columns='method', values='invalid_rate').reindex(TASKS)
    x = np.arange(len(TASKS)); w = .38
    for k, (col, colr, lab) in enumerate([('chain_of_thought', BLUE, 'Chain-of-thought'), ('self_consistency_3', ORANGE, 'Self-consistency (3)')]):
        b = ax.bar(x + (k - .5) * (w + .02), p[col], w, color=colr, label=lab)
        ax.bar_label(b, labels=[f'{v:.0%}' for v in p[col]], fontsize=7, color=INK2, padding=2)
    ax.set_xticks(x, TASKS); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    ax.set_title(f'{m}: unparsable generated labels (test)', loc='left', fontsize=10); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / 'fig3_invalid_rate.png', dpi=200); plt.close(fig)

# 4. Downstream TF-IDF/LR macro-F1 trained on gold seed + LLM-labelled pool
DM = ['seed_only', 'zero_shot', 'few_shot', 'calibrated_few_shot', 'chain_of_thought', 'die_prompt', 'fixed_error_questions', 'gold_oracle']
COL = dict(zip(DM, ['#b3b3b3', '#f2a600', ORANGE, '#00b894', '#ee7fac', BLUE, '#6a4ce2', INK]))
fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 3.8), squeeze=False, sharey=True)
for ax, m in zip(axes[0], models):
    p = ds[ds.model == m].pivot_table(index='task', columns='method', values='macro_f1').reindex(TASKS)[DM]
    x = np.arange(len(TASKS)); w = .85 / len(DM)
    for k, meth in enumerate(DM): ax.bar(x + (k - len(DM) / 2 + .5) * w, p[meth], w * .9, color=COL[meth], label=meth)
    ax.set_xticks(x, TASKS); ax.set_ylim(.2, .9); ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    ax.set_title(f'{m}: downstream char-TF-IDF/LR macro-F1 (100 gold + 300 LLM labels)', loc='left', fontsize=10)
axes[0, -1].legend(frameon=False, fontsize=7, ncol=1, bbox_to_anchor=(1.01, 1), loc='upper left')
fig.tight_layout(); fig.savefig(FIG / 'fig4_downstream.png', dpi=200); plt.close(fig)

# markdown tables
with open(FIG / 'tables.md', 'w') as f:
    for m in models:
        p = t[t.model == m].pivot_table(index='method', columns='task', values='macro_f1').reindex(ORDER)[TASKS]; p['mean'] = p.mean(axis=1)
        f.write(f'\n### {m}: test macro-F1\n\n' + p.round(3).to_markdown() + '\n')
        p = ds[ds.model == m].pivot_table(index='method', columns='task', values='macro_f1')[TASKS]; p['mean'] = p.mean(axis=1)
        f.write(f'\n### {m}: downstream macro-F1\n\n' + p.sort_values('mean', ascending=False).round(3).to_markdown() + '\n')
print('wrote', FIG)
