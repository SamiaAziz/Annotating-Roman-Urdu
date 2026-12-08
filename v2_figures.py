"""Line graphs + tables for the extended v2 run (fixed datasets, 250 human labels, 500 test / 1000 pool per task).
Usage: python v2_figures.py results_v2 results_fixed     (v2 run, earlier pilot run for the before/after chart)"""
import sys, json, glob
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from scipy.stats import binomtest
sys.path.insert(0, str(Path(__file__).parent)); import study

V2, P1 = Path(sys.argv[1]), Path(sys.argv[2]); FIG = V2 / 'figures'; FIG.mkdir(exist_ok=True)
TASKS = ['ru2', 'ru5', 'emotion', 'ruecd', 'toxic']; NAME = {'qwen2': 'Qwen2-7B', 'llama3': 'Llama-3-8B'}
COL = dict(zip(TASKS, ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'])); MK = dict(zip(TASKS, 'osD^v'))
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'text.color': INK})

def load(root, name):
    d = pd.read_csv(root / f'all_{name}.csv'); p = d.run_path.str.split('/'); d['model'] = p.str[1]; d['task'] = p.str[2]; d['seed'] = d.run_path.str.extract(r'seed(\d+)')[0].astype(int); return d
t, ds, pool, cmp = (load(V2, n) for n in ['test_metrics', 'downstream_metrics', 'pool_metrics', 'paired_comparisons'])
t1 = load(P1, 'test_metrics')
MODELS = [m for m in NAME if m in set(t.model)]

def spread(vals, gap):
    out, last = [], -9
    for v, k in sorted(vals): last = max(v, last + gap); out.append((v, k, last))
    return out

def panel_lines(ax, x, series):
    for task, y in series.items():
        ax.plot(x, y, color=COL[task], lw=2, marker=MK[task], ms=6, mec='#ffffff', mew=1.2, zorder=3)
    mean = np.nanmean(np.array(list(series.values())), axis=0)
    ax.plot(x, mean, color=INK, lw=2.5, ls='--', marker='o', ms=5, zorder=4)
    lo, hi = ax.get_ylim(); gap = (hi - lo) * .045
    for v, task, pos in spread([(y[-1], k) for k, y in series.items()] + [(mean[-1], 'mean')], gap):
        ax.text(x[-1] + .12, pos, task, va='center', fontsize=8, color=INK if task == 'mean' else INK2, fontweight='bold' if task == 'mean' else 'normal')
    ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True); return mean

def ladder(d, steps, title, ylabel, fname, note):
    fig, axes = plt.subplots(1, len(MODELS), figsize=(6.6 * len(MODELS), 4.9), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], MODELS):
        x = np.arange(len(steps)); s = {k: [d[(d.model == m) & (d.task == k) & (d.method == meth)].macro_f1.mean() for meth, _ in steps] for k in TASKS}
        ax.set_ylim(min(min(v) for v in s.values()) - .04, max(max(v) for v in s.values()) + .03)
        mean = panel_lines(ax, x, s)
        for xi, v in zip(x, mean): ax.annotate(f'{v:.3f}', (xi, v), xytext=(0, -14), textcoords='offset points', ha='center', fontsize=7.5)
        ax.set_xticks(x, [l for _, l in steps]); ax.set_xlim(-.3, len(steps) - .3); ax.set_title(f'{NAME[m]}: {title}', loc='left', fontsize=10)
    axes[0, 0].set_ylabel(ylabel); fig.text(.01, .01, note, color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(FIG / fname, dpi=200); plt.close(fig)

NOTE = 'Dashed black = mean over 5 tasks; each point averages seeds ' + ','.join(map(str, sorted(set(t.seed)))) + '. 500 test texts/task, 250 human labels, 4-bit, near-duplicate-grouped splits.'
# L1: what each component adds
ladder(t, [('zero_shot', 'Zero-shot'), ('few_shot', 'Few-shot'), ('calibrated_few_shot', '+ calibration'),
           ('die_prompt', '+ extra views &\ndiagnostic\nquestions (DiE)')],
       'adding DiE components one at a time', 'Test macro-F1', 'v2_line1_component_ladder.png', NOTE)
# L3: downstream label source
ladder(ds, [('seed_only', '250 human\nlabels only'), ('zero_shot', '+1000 zero-shot\nlabels'), ('few_shot', '+1000 few-shot\nlabels'),
            ('die_prompt', '+1000 DiE\nlabels'), ('gold_oracle', '+1000 human\nlabels (oracle)')],
       'downstream classifier by label source', 'Downstream TF-IDF macro-F1', 'v2_line3_downstream.png', NOTE)

# L2: F1 vs number of questions (Bayes replay of adaptive-EIG ablation, and DiE fusion is in the tables)
rows = []
for m in MODELS:
    for task in TASKS:
      for run in [r for r in map(Path, sorted(glob.glob(str(V2 / 'runs' / m / task / '*budget250*')))) if (r / 'test_metrics.csv').exists()]:
        K = len(study.CLASSES[task]); seed = int(run.name.split('seed')[1].split('_')[0])
        a = pd.read_csv(run / 'test_annotations.csv'); ev = json.loads((run / 'test_die_evidence.json').read_text())
        L = np.load(run / 'answer_likelihood.npy'); y = a.label.map({c: i for i, c in enumerate(study.CLASSES[task])}).to_numpy()
        post = np.array([json.loads(r) for r in a.few_shot_probs]); sel = np.array(ev['selected_question_ids']); ans = np.array(ev['selected_answer_probabilities'])
        for j in range(sel.shape[1] + 1):
            rows.append(dict(model=m, task=task, seed=seed, questions=j, macro_f1=f1_score(y, post.argmax(1), labels=np.arange(K), average='macro', zero_division=0)))
            if j < sel.shape[1]: post = study.update(post, L[sel[:, j]], ans[:, j])
qs = pd.DataFrame(rows)
chk = qs[qs.questions == qs.questions.max()].merge(t[t.method == 'die_without_learned_fusion'][['model', 'task', 'seed', 'macro_f1']], on=['model', 'task', 'seed'])
assert np.allclose(chk.macro_f1_x, chk.macro_f1_y), chk
fig, axes = plt.subplots(1, len(MODELS), figsize=(5.6 * len(MODELS), 4.4), sharey=True, squeeze=False)
for ax, m in zip(axes[0], MODELS):
    q = qs[qs.model == m]; s = {k: q[q.task == k].groupby('questions').macro_f1.mean().to_numpy() for k in TASKS}
    ax.set_ylim(min(min(v) for v in s.values()) - .03, max(max(v) for v in s.values()) + .03)
    panel_lines(ax, np.arange(4), s); ax.set_xticks(range(4), ['0\n(few-shot)', '1', '2', '3']); ax.set_xlim(-.2, 3.6)
    ax.set_xlabel('Diagnostic questions asked per text'); ax.set_title(f'{NAME[m]}: Bayesian update after each question', loc='left', fontsize=10)
axes[0, 0].set_ylabel('Test macro-F1 (no learned fusion)')
fig.tight_layout(); fig.savefig(FIG / 'v2_line2_f1_vs_questions.png', dpi=200); plt.close(fig)

# L4: pilot (v1) vs extended (v2), mean F1 per method
SL = [('zero_shot', 'zero_shot'), ('few_shot', 'few_shot'), ('calibrated_few_shot', 'calibrated_few_shot'), ('chain_of_thought', 'chain_of_thought'),
      ('die_prompt', 'die_prompt')]
SC = dict(zip([k for k, _ in SL], ['#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2'])); SM = dict(zip([k for k, _ in SL], 'osD^P'))
fig, axes = plt.subplots(1, len(MODELS), figsize=(5.8 * len(MODELS), 5.2), sharey=True, squeeze=False)
for ax, m in zip(axes[0], MODELS):
    L_, R_ = [], []
    for k, k1 in SL:
        a, b = t1[(t1.model == m) & (t1.method == k1)].macro_f1.mean(), t[(t.model == m) & (t.method == k)].macro_f1.mean()
        L_.append((a, k)); R_.append((b, k)); ax.plot([0, 1], [a, b], color=SC[k], lw=2, marker=SM[k], ms=7, mec='#ffffff', mew=1.2)
    for v, k, pos in spread(L_, .022): ax.text(-.06, pos, f'{v:.3f}', ha='right', va='center', fontsize=7.5, color=INK2)
    for v, k, pos in spread(R_, .022): ax.text(1.06, pos, f'{v:.3f}  {k}', ha='left', va='center', fontsize=7.5, color=INK2)
    ax.set_xticks([0, 1], ['Pilot (v1)\n100 labels, 200 test', 'Extended (v2)\n250 labels, 500 test']); ax.set_xlim(-.3, 2.1)
    ax.grid(axis='y', color=GRID); ax.set_title(f'{NAME[m]}: pilot vs extended run', loc='left', fontsize=10, pad=12)
axes[0, 0].set_ylabel('Mean test macro-F1 over 5 tasks')
fig.text(.01, .01, 'v1 DiE = adaptive EIG with 3 questions; v2 DiE = error-ranked diagnostic evidence + multi-view cross-validated fusion. Data splits differ (v2 removes near-duplicate leakage).', color=INK2, fontsize=7.5)
fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(FIG / 'v2_line4_pilot_vs_extended.png', dpi=200); plt.close(fig)

# Tables
ORDER = ['zero_shot', 'few_shot', 'retrieval_few_shot', 'calibrated_few_shot', 'chain_of_thought', 'self_consistency_3', 'die_prompt',
         'die_adaptive_eig', 'die_without_learned_fusion', 'fixed_error_questions', 'fixed_generic_questions', 'random_questions', 'adaptive_unfiltered',
         'seed_char_lr', 'full_gold_char_lr']
def piv(d, val, order=ORDER, mean=True):
    out = {}
    for m in MODELS:
        p = d[d.model == m].pivot_table(index='method', columns='task', values=val).reindex([o for o in order if o in set(d[d.model == m].method)])[TASKS]
        if mean: p['mean'] = p.mean(axis=1)
        out[m] = p.round(3)
    return out
sel = []
for m in MODELS:
    for task in TASKS:
      for run in [r for r in map(Path, sorted(glob.glob(str(V2 / 'runs' / m / task / '*budget250*')))) if (r / 'test_metrics.csv').exists()]:
        pr = json.loads((run / 'protocol.json').read_text())
        sel.append(dict(model=m, task=task, seed=pr['seed'], questions=pr['die_selected_questions'], C=pr['die_C']))
with open(FIG / 'v2_tables.md', 'w') as f:
    def w(title, tabs):
        for m, p in tabs.items(): f.write(f'\n### {title}: {NAME[m]}\n\n{p.to_markdown()}\n')
    w('Test macro-F1', piv(t, 'macro_f1')); w('Test accuracy', piv(t, 'accuracy')); w("Test Cohen's kappa", piv(t, 'kappa'))
    w('Invalid output rate (test)', piv(t[t.method.isin(['chain_of_thought', 'self_consistency_3'])], 'invalid_rate', mean=False))
    w('Annotation-pool macro-F1 (1000 texts)', piv(pool, 'macro_f1'))
    w('Downstream TF-IDF/LR macro-F1', piv(ds, 'macro_f1', ['seed_only'] + ORDER + ['gold_oracle']))
    q = qs.pivot_table(index=['model', 'questions'], columns='task', values='macro_f1')[TASKS]; q['mean'] = q.mean(axis=1)
    f.write('\n### Macro-F1 after each adaptive question (Bayes update, no fusion)\n\n' + q.round(3).to_markdown() + '\n')
    f.write('\n### DiE configuration chosen by 5-fold CV on the human seed\n\n' + pd.DataFrame(sel).to_markdown(index=False) + '\n')
    from scipy.stats import wilcoxon
    seeds = sorted(set(t.seed)); f.write(f'\nSeeds: {seeds}. All tables above are means over seeds.\n')
    KEY = ['few_shot', 'calibrated_few_shot', 'chain_of_thought', 'self_consistency_3', 'die_adaptive_eig', 'die_prompt']
    for m in MODELS:
        g = t[(t.model == m) & t.method.isin(KEY)].groupby(['method', 'task']).macro_f1.agg(['mean', 'std']).reset_index()
        g['cell'] = g.apply(lambda r: f"{r['mean']:.3f} ± {0 if np.isnan(r['std']) else r['std']:.3f}", axis=1)
        f.write(f'\n### Test macro-F1, mean ± SD over seeds: {NAME[m]}\n\n' + g.pivot(index='method', columns='task', values='cell').reindex(KEY)[TASKS].to_markdown() + '\n')
    c = cmp.copy(); c['sig'] = (c.mcnemar_holm_p < .05) & (c.delta_f1 > 0); c['worse'] = (c.mcnemar_holm_p < .05) & (c.delta_f1 < 0)
    for m in MODELS:
        g = c[c.model == m].groupby(['reference', 'task']).agg(d=('delta_f1', 'mean'), w=('sig', 'sum'), l=('worse', 'sum'), n=('sig', 'size')).reset_index()
        g['cell'] = g.apply(lambda r: f"{r.d:+.3f} (better {r.w}/{r.n}, worse {r.l}/{r.n})", axis=1)
        f.write(f'\n### DiE minus reference: mean ΔF1 over seeds; seeds where Holm-McNemar p<.05: {NAME[m]}\n\n' + g.pivot(index='reference', columns='task', values='cell')[TASKS].to_markdown() + '\n')
    f.write('\n### Across tasks × seeds: DiE vs reference (Wilcoxon signed-rank on per-run macro-F1)\n\n| model | reference | mean ΔF1 | DiE wins / runs | p |\n|---|---|---|---|---|\n')
    for m in MODELS:
        for ref in KEY[:-1]:
            a = t[(t.model == m) & (t.method == 'die_prompt')].set_index(['task', 'seed']).macro_f1; b = t[(t.model == m) & (t.method == ref)].set_index(['task', 'seed']).macro_f1.reindex(a.index)
            dd = (a - b).to_numpy(); pv = wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0
            f.write(f'| {NAME[m]} | {ref} | {dd.mean():+.3f} | {int((dd > 0).sum())} / {len(dd)} | {pv:.3f} |\n')
print('ok', FIG)
