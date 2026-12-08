"""Line graphs comparing Maab et al. (2026) with our methods on RUHSOLD.
Reads: results_v2/repro_summary_*_bf16.csv and results_ruhsold_full/runs/*/*/*/{test_metrics,paired_comparisons}.csv
Writes: figures_maab/maab_line{1..4}_*.png"""
import glob, os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'figures_maab'; os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 11, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
CELLS = [('qwen2', 'ru2'), ('qwen2', 'ru5'), ('llama3', 'ru2'), ('llama3', 'ru5')]
XL = ['Qwen2\n2-class', 'Qwen2\n5-class', 'Llama-3\n2-class', 'Llama-3\n5-class']
X = range(len(CELLS))
# fixed categorical order; marker + line style give a second, non-colour cue
STY = {
    'die_prompt':          ('Our DiE-Prompt v2',          '#257de0', 'o', '-'),
    'maab2026_zero_shot':  ('Maab et al. zero-shot',      '#f47230', 's', '--'),
    'few_shot':            ('Our few-shot',               '#f2a600', '^', '-'),
    'maab2026_few_shot':   ('Maab et al. few-shot',       '#ee7fac', 'v', '--'),
}

def run_dir(m, t):
    return glob.glob(f'results_ruhsold_full/runs/{m}/{t}/4bit_seed42_*')[0]

tm = {c: pd.read_csv(f'{run_dir(*c)}/test_metrics.csv').set_index('method') for c in CELLS}
pc = {c: pd.read_csv(f'{run_dir(*c)}/paired_comparisons.csv').set_index('reference') for c in CELLS}
rp = pd.concat(pd.read_csv(f) for f in glob.glob('results_v2/repro_summary_*_bf16.csv'))
rp = rp.set_index(['model', 'task', 'method'])

def line(ax, ys, key, label=None, lw=2, end_label=True):
    name, col, mk, ls = STY[key] if key in STY else key
    ax.plot(list(X), ys, color=col, marker=mk, ls=ls, lw=lw, ms=8, mec='white', mew=2, label=label or name, zorder=3)
    return col

def finish(ax, title, ylabel, fn, ylim=(0, 100), note=None):
    place_labels(ax)
    ax.set_xticks(list(X)); ax.set_xticklabels(XL)
    ax.set_ylim(*ylim); ax.set_ylabel(ylabel); ax.grid(axis='y', color=GRID, lw=1); ax.set_axisbelow(True)
    ax.set_title(title, loc='left', color=INK, fontsize=13, fontweight='bold', pad=14)
    ax.legend(frameon=False, loc='lower left', fontsize=9.5)
    if note: ax.figure.text(0.01, 0.01, note, fontsize=8.5, color=INK2)
    ax.figure.tight_layout(rect=(0, 0.06 if note else 0, 1, 1)); ax.figure.savefig(f'{OUT}/{fn}', dpi=160); plt.close(ax.figure)

_LAB = {}
def label_points(ax, ys, col, dy=2.2):
    _LAB.setdefault(ax, []).append(list(ys))

def place_labels(ax):
    """Highest series at each x is labelled above, lowest below, any in between to the right."""
    series = _LAB.pop(ax, [])
    for x in X:
        vals = sorted((s[x] for s in series), reverse=True)
        for i, y in enumerate(vals):
            if i == 0: off, ha = (0, 9), 'center'
            elif i == len(vals) - 1: off, ha = (0, -17), 'center'
            else: off, ha = (11, -4), 'left'
            if x == len(XL) - 1 and ha == 'left': off, ha = (-11, -4), 'right'
            ax.annotate(f'{y:.1f}', (x, y), xytext=off, textcoords='offset points', ha=ha, fontsize=9, color=INK,
                        bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85), zorder=5)

# 1 + 2: head-to-head, same texts and same model
for metric, fn, yl in [('macro_f1', 'maab_line1_headtohead_macro_f1.png', 'Macro-F1 (%)'),
                       ('accuracy', 'maab_line2_headtohead_accuracy.png', 'Accuracy (%)')]:
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for k in ['die_prompt', 'maab2026_zero_shot', 'few_shot', 'maab2026_few_shot']:
        ys = [100 * tm[c].loc[k, metric] for c in CELLS]
        col = line(ax, ys, k, lw=2.6 if k == 'die_prompt' else 2)
        if k in ('die_prompt', 'maab2026_few_shot', 'maab2026_zero_shot'): label_points(ax, ys, col)
    finish(ax, f'Head-to-head on the same RUHSOLD test texts: {yl.split(" ")[0]}', yl, fn,
           note='Full cleaned RUHSOLD test sets (2,001 texts 2-class, 1,844 texts 5-class); same 4-bit model for every method; seed 42.\n'
                'Solid lines = ours, dashed = Maab et al.')

# 3: published vs reproduced (their code), zero- and few-shot
fig, axs = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
for ax, shot in zip(axs, ['zero', 'few']):
    pub = [rp.loc[(m, t, shot), 'published_macro_f1_pct'] for m, t in CELLS]
    rep = [100 * rp.loc[(m, t, shot), 'macro_f1'] for m, t in CELLS]
    line(ax, pub, ('Published in their paper', '#257de0', 'o', '-'))
    line(ax, rep, ('Re-run with their released code', '#f47230', 's', '--'))
    label_points(ax, pub, None); label_points(ax, rep, None)
    ax.set_xticks(list(X)); ax.set_xticklabels(XL); ax.set_ylim(0, 100); ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    ax.set_title(f'{shot.capitalize()}-shot prompt', loc='left', fontsize=12, color=INK)
    ax.legend(frameon=False, loc='lower left', fontsize=9.5)
axs[0].set_ylabel('Macro-F1 (%)')
fig.suptitle('Reproducing Maab et al. (2026): published vs re-run', x=0.01, ha='left', fontsize=13, fontweight='bold', color=INK)
for ax in axs: place_labels(ax)
fig.text(0.01, 0.01, 'Their official code (commit dd2e928), English prompts, bf16, greedy decoding, full original test set (2,003 texts). '
         'Few-shot prompts rebuilt from their Table 10.', fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.95)); fig.savefig(f'{OUT}/maab_line3_published_vs_reproduced.png', dpi=160); plt.close(fig)

# 4: everything on one chart — best published, best reproduced, ours
fig, ax = plt.subplots(figsize=(9, 5.6))
best_pub = [max(rp.loc[(m, t, s), 'published_macro_f1_pct'] for s in ('zero', 'few')) for m, t in CELLS]
best_rep = [max(100 * rp.loc[(m, t, s), 'macro_f1'] for s in ('zero', 'few')) for m, t in CELLS]
die = [100 * tm[c].loc['die_prompt', 'macro_f1'] for c in CELLS]
line(ax, die, 'die_prompt', lw=2.6); label_points(ax, die, None)
line(ax, best_pub, ('Maab et al. as published (best prompt)', '#f47230', 's', ':')); label_points(ax, best_pub, None)
line(ax, best_rep, ('Maab et al. re-run with their code (best prompt)', '#ee7fac', 'v', '--')); label_points(ax, best_rep, None)
finish(ax, 'Where we stand: ours vs Maab et al. published and re-run', 'Macro-F1 (%)', 'maab_line4_published_reproduced_ours.png',
       note='Published/re-run: original test set (2,003 texts). Ours: cleaned, de-duplicated test set (2,001 / 1,844 texts). seed 42.')

# 5: DiE gain over each Maab prompt, with 95% paired-bootstrap CI
fig, ax = plt.subplots(figsize=(9, 5.4))
for ref, sty in [('maab2026_zero_shot', STY['maab2026_zero_shot']), ('maab2026_few_shot', STY['maab2026_few_shot'])]:
    d = [100 * pc[c].loc[ref, 'delta_f1'] for c in CELLS]
    lo = [100 * pc[c].loc[ref, 'ci_low'] for c in CELLS]; hi = [100 * pc[c].loc[ref, 'ci_high'] for c in CELLS]
    name, col, mk, ls = sty
    ax.fill_between(list(X), lo, hi, color=col, alpha=0.15, lw=0)
    line(ax, d, (f'DiE v2 minus {name}', col, mk, ls)); label_points(ax, d, None)
ax.axhline(0, color=INK2, lw=1.2)
ax.text(3.05, 1, 'no difference', fontsize=8.5, color=INK2, va='bottom', ha='right')
finish(ax, 'How much better DiE-Prompt v2 is than Maab et al. (same texts)', 'Macro-F1 gain (points)',
       'maab_line5_die_gain_with_ci.png', ylim=(-10, 55),
       note='Shaded band = 95% paired bootstrap confidence interval (2,000 resamples). Above 0 = ours better. '
            'Only Qwen2 5-class vs their few-shot touches 0.')
print('written:', sorted(os.listdir(OUT)))
