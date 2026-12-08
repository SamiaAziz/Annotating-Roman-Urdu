"""Line graphs and full result tables for the corrected-prompt pilot.
Usage: python line_figures.py results_fixed results   (fixed run, original-prompt run)"""
import sys, json, glob
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
sys.path.insert(0, str(Path(__file__).parent)); import study

FX, OR = Path(sys.argv[1]), Path(sys.argv[2]); FIG = FX / 'audit_figures'; FIG.mkdir(exist_ok=True)
TASKS = ['ru2', 'ru5', 'emotion', 'ruecd', 'toxic']; MODELS = ['qwen2', 'llama3']; NAME = {'qwen2': 'Qwen2-7B', 'llama3': 'Llama-3-8B'}
COL = dict(zip(TASKS, ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'])); MK = dict(zip(TASKS, 'osD^v'))
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'text.color': INK})

def load(root, name):
    d = pd.read_csv(root / f'all_{name}.csv'); p = d.run_path.str.split('/'); d['model'] = p.str[1]; d['task'] = p.str[2]; return d
t, ds, pool, cmp = (load(FX, n) for n in ['test_metrics', 'downstream_metrics', 'pool_metrics', 'paired_comparisons'])
t0 = load(OR, 'test_metrics')

def panel_lines(ax, x, series, labels_at_end=True):
    """series: {task: yvalues}; draws one 2px line per task + bold mean, direct labels at right end."""
    for task, y in series.items():
        ax.plot(x, y, color=COL[task], lw=2, marker=MK[task], ms=6, mec='#ffffff', mew=1.2, zorder=3)
    mean = np.nanmean(np.array(list(series.values())), axis=0)
    ax.plot(x, mean, color=INK, lw=2.5, ls='--', marker='o', ms=5, zorder=4)
    if labels_at_end:
        ends = sorted([(y[-1], task) for task, y in series.items()] + [(mean[-1], 'mean')])
        last = -9
        for v, task in ends:  # nudge labels apart to avoid collisions
            pos = max(v, last + .028); last = pos
            ax.annotate(task, (x[-1], v), xytext=(10, (pos - v) * 330), textcoords='offset points', va='center', fontsize=8,
                        color=INK if task == 'mean' else INK2, fontweight='bold' if task == 'mean' else 'normal')
    ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
    return mean

# ---------- L1: component ladder ----------
LADDER = [('zero_shot', 'Zero-shot'), ('few_shot', 'Few-shot'), ('calibrated_few_shot', '+ Learned\ncalibration'),
          ('fixed_error_questions', '+ 3 diagnostic\nquestions (fixed)'), ('die_prompt', '+ Adaptive\nselection (DiE)')]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, m in zip(axes, MODELS):
    x = np.arange(len(LADDER)); s = {task: [t[(t.model == m) & (t.task == task) & (t.method == k)].macro_f1.iloc[0] for k, _ in LADDER] for task in TASKS}
    mean = panel_lines(ax, x, s)
    for xi, v in zip(x, mean): ax.annotate(f'{v:.3f}', (xi, v), xytext=(0, -14), textcoords='offset points', ha='center', fontsize=7.5, color=INK)
    ax.set_xticks(x, [l for _, l in LADDER]); ax.set_xlim(-.3, len(LADDER) - .4); ax.set_title(f'{NAME[m]}: adding DiE components one at a time', loc='left', fontsize=10)
axes[0].set_ylabel('Test macro-F1')
fig.text(.01, .01, 'Dashed black = mean over 5 tasks. Pilot: 200 test texts/task, 100 human labels, 4-bit, seed 42.', color=INK2, fontsize=8)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(FIG / 'line1_component_ladder.png', dpi=200); plt.close(fig)

# ---------- L2: F1 after each sequential question (Bayesian posterior, replayed from saved evidence) ----------
rows = []
for m in MODELS:
    for task in TASKS:
        run = Path(glob.glob(str(FX / 'runs' / m / task / '*'))[0]); K = len(study.CLASSES[task])
        a = pd.read_csv(run / 'test_annotations.csv'); ev = json.loads((run / 'test_die_evidence.json').read_text())
        L = np.load(run / 'answer_likelihood.npy'); y = a.label.map({c: i for i, c in enumerate(study.CLASSES[task])}).to_numpy()
        post = np.array([json.loads(r) for r in a.few_shot_probs]); sel = np.array(ev['selected_question_ids']); ans = np.array(ev['selected_answer_probabilities'])
        for j in range(sel.shape[1] + 1):
            rows.append(dict(model=m, task=task, questions=j, macro_f1=f1_score(y, post.argmax(1), labels=np.arange(K), average='macro', zero_division=0)))
            if j < sel.shape[1]: post = study.update(post, L[sel[:, j]], ans[:, j])
qs = pd.DataFrame(rows)
# sanity: replay must reproduce the logged die_without_learned_fusion score
chk = qs[qs.questions == 3].merge(t[t.method == 'die_without_learned_fusion'][['model', 'task', 'macro_f1']], on=['model', 'task'])
assert np.allclose(chk.macro_f1_x, chk.macro_f1_y), chk
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, m in zip(axes, MODELS):
    q = qs[qs.model == m]; s = {task: q[q.task == task].sort_values('questions').macro_f1.to_numpy() for task in TASKS}
    panel_lines(ax, np.arange(4), s); ax.set_xticks(range(4), ['0\n(few-shot only)', '1', '2', '3']); ax.set_xlim(-.2, 3.6)
    ax.set_xlabel('Diagnostic questions asked per text'); ax.set_title(f'{NAME[m]}: Bayesian update after each question', loc='left', fontsize=10)
axes[0].set_ylabel('Test macro-F1 (no learned fusion)')
fig.tight_layout(); fig.savefig(FIG / 'line2_f1_vs_questions.png', dpi=200); plt.close(fig)

# ---------- L3: downstream classifier vs label source ----------
DS = [('seed_only', '100 human\nlabels only'), ('zero_shot', '+300 zero-shot\nLLM labels'), ('few_shot', '+300 few-shot\nLLM labels'),
      ('die_prompt', '+300 DiE\nLLM labels'), ('gold_oracle', '+300 human\nlabels (oracle)')]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, m in zip(axes, MODELS):
    x = np.arange(len(DS)); s = {task: [ds[(ds.model == m) & (ds.task == task) & (ds.method == k)].macro_f1.iloc[0] for k, _ in DS] for task in TASKS}
    mean = panel_lines(ax, x, s)
    for xi, v in zip(x, mean): ax.annotate(f'{v:.3f}', (xi, v), xytext=(0, -14), textcoords='offset points', ha='center', fontsize=7.5)
    ax.set_xticks(x, [l for _, l in DS]); ax.set_xlim(-.3, len(DS) - .4); ax.set_title(f'{NAME[m]}: downstream TF-IDF classifier by label source', loc='left', fontsize=10)
axes[0].set_ylabel('Downstream test macro-F1')
fig.tight_layout(); fig.savefig(FIG / 'line3_downstream_label_source.png', dpi=200); plt.close(fig)

# ---------- L4: original vs corrected prompt (slope chart, mean over tasks) ----------
SL = ['zero_shot', 'few_shot', 'calibrated_few_shot', 'chain_of_thought', 'self_consistency_3', 'die_prompt']
SC = dict(zip(SL, ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#6a4ce2'])); SM = dict(zip(SL, 'osD^vP'))
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
def spread(vals, gap=.042, top=.78):
    """Label y-positions >= gap apart, kept under `top` (shift the stack down if needed)."""
    out, last = [], -9
    for v, k in sorted(vals): last = max(v, last + gap); out.append([v, k, last])
    over = max(0, out[-1][2] - top)
    for o in out: o[2] -= over
    for i in range(len(out) - 2, -1, -1): out[i][2] = min(out[i][2], out[i + 1][2] - gap)
    return out
for ax, m in zip(axes, MODELS):
    left, right = [], []
    for k in SL:
        a, b = t0[(t0.model == m) & (t0.method == k)].macro_f1.mean(), t[(t.model == m) & (t.method == k)].macro_f1.mean()
        left.append((a, k)); right.append((b, k))
        ax.plot([0, 1], [a, b], color=SC[k], lw=2, marker=SM[k], ms=7, mec='#ffffff', mew=1.2)
    for v, k, pos in spread(left): ax.annotate(f'{v:.2f}', (0, v), xytext=(-10, 0), textcoords='offset points', ha='right', va='center', fontsize=7.5, color=INK2) if False else ax.text(-.06, pos, f'{v:.2f}', ha='right', va='center', fontsize=7.5, color=INK2)
    for v, k, pos in spread(right): ax.text(1.06, pos, f'{v:.2f}  {k}', ha='left', va='center', fontsize=7.5, color=INK2)
    ax.set_xticks([0, 1], ['Original prompt\n(one message)', 'Corrected prompt\n(one turn per demo)']); ax.set_xlim(-.3, 2.0); ax.set_ylim(0, .8)
    ax.grid(axis='y', color=GRID); ax.set_title(f'{NAME[m]}: effect of the prompt-format fix', loc='left', fontsize=10, pad=12)
axes[0].set_ylabel('Mean test macro-F1 over 5 tasks')
fig.tight_layout(); fig.savefig(FIG / 'line4_prompt_fix_slope.png', dpi=200); plt.close(fig)

# ---------- full tables ----------
ORDER = ['zero_shot', 'few_shot', 'retrieval_few_shot', 'calibrated_few_shot', 'chain_of_thought', 'self_consistency_3', 'die_prompt',
         'die_without_learned_fusion', 'fixed_error_questions', 'fixed_generic_questions', 'random_questions', 'adaptive_unfiltered', 'seed_char_lr', 'full_gold_char_lr']
def piv(d, val, order=ORDER, mean=True):
    out = {}
    for m in MODELS:
        p = d[d.model == m].pivot_table(index='method', columns='task', values=val).reindex([o for o in order if o in set(d.method)])[TASKS]
        if mean: p['mean'] = p.mean(axis=1)
        out[m] = p.round(3)
    return out
with open(FIG / 'all_tables.md', 'w') as f:
    def w(title, tabs):
        for m, p in tabs.items(): f.write(f'\n### {title}: {NAME[m]}\n\n{p.to_markdown()}\n')
    w('Test macro-F1', piv(t, 'macro_f1')); w('Test accuracy', piv(t, 'accuracy')); w("Test Cohen's kappa vs gold", piv(t, 'kappa'))
    w('Invalid output rate (test)', piv(t[t.method.isin(['chain_of_thought', 'self_consistency_3'])], 'invalid_rate', mean=False))
    w('Annotation-pool macro-F1', piv(pool, 'macro_f1'))
    w('Downstream TF-IDF/LR macro-F1', piv(ds, 'macro_f1', ['seed_only'] + ORDER + ['gold_oracle']))
    w('Original-prompt run, test macro-F1', piv(t0, 'macro_f1'))
    q = qs.pivot_table(index=['model', 'questions'], columns='task', values='macro_f1')[TASKS]; q['mean'] = q.mean(axis=1)
    f.write('\n### Macro-F1 after each sequential question (no learned fusion)\n\n' + q.round(3).to_markdown() + '\n')
    c = cmp.copy(); c['cell'] = c.apply(lambda r: f"{r.delta_f1:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] p={r.mcnemar_holm_p:.3f}", axis=1)
    for m in MODELS: f.write(f'\n### DiE minus reference, 95% CI, Holm p: {NAME[m]}\n\n' + c[c.model == m].pivot(index='reference', columns='task', values='cell')[TASKS].to_markdown() + '\n')
print('ok', FIG)
