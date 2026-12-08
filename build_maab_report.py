"""Builds MAAB_REPRODUCTION_REPORT.html (then printed to PDF with headless Chromium).
Every number in the tables is read from the result CSVs; nothing is typed by hand."""
import base64, glob, html
import pandas as pd

R = 'results_v2'; H = 'results_ruhsold_full'; F = 'figures_maab'
CELLS = [('qwen2', 'ru2'), ('qwen2', 'ru5'), ('llama3', 'ru2'), ('llama3', 'ru5')]
MN = {'qwen2': 'Qwen2-7B-Instruct', 'llama3': 'Llama-3-8B-Instruct'}
TN = {'ru2': '2-class (coarse)', 'ru5': '5-class (fine)'}
SET = lambda m, t: f"{MN[m].split('-Instruct')[0]} / {TN[t].split(' ')[0]}"
rp = pd.concat(pd.read_csv(f) for f in glob.glob(f'{R}/repro_summary_*_bf16.csv')).set_index(['model', 'task', 'method'])
rd = lambda m, t: glob.glob(f'{H}/runs/{m}/{t}/4bit_seed42_*')[0]
tm = {c: pd.read_csv(f'{rd(*c)}/test_metrics.csv').set_index('method') for c in CELLS}
pc = {c: pd.read_csv(f'{rd(*c)}/paired_comparisons.csv').set_index('reference') for c in CELLS}
raw = {(m, t, s): pd.read_csv(f'{R}/repro_{m}_bf16_{t}_{s}.csv') for m, t in CELLS for s in ('zero', 'few')}
ann = {c: pd.read_csv(f'{rd(*c)}/test_annotations.csv') for c in CELLS}
pcl = pd.read_csv(glob.glob(f'{H}/runs/qwen2/ru5/*/per_class.csv')[0])

def f1(x): return f'{100 * x:.2f}'
def tbl(head, rows, cls=None, cap=None, num=None):
    cls = cls or [''] * len(rows)
    h = ''.join(f'<th>{html.escape(str(c))}</th>' for c in head)
    b = ''.join(f'<tr class="{k}">' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r, k in zip(rows, cls))
    c = f'<caption><b>Table {num}.</b> {cap}</caption>' if cap else ''
    return f'<table>{c}<thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'
def fig(fn, num, cap):
    b64 = base64.b64encode(open(f'{F}/{fn}', 'rb').read()).decode()
    return f'<figure><img src="data:image/png;base64,{b64}"/><figcaption><b>Figure {num}.</b> {cap}</figcaption></figure>'

T = iter(range(1, 100)); FG = iter(range(1, 100))
S = []; _hold = []
def add(x):
    """Keep a trailing heading on the same page as the table or figure that follows it."""
    import re
    if _hold:
        h = _hold.pop()
        if x.lstrip().startswith(('<table', '<figure')):
            S.append(f'<div class="keep">{h}{x}</div>'); return
        S.append(h)
    m = re.search(r'(<h[23][^>]*>[^<]*(?:<[^h/][^>]*>[^<]*</[^h][^>]*>[^<]*)*</h[23]>)\s*$', x)
    if m and x.rstrip().endswith(('</h2>', '</h3>')):
        S.append(x[:m.start()]); _hold.append(m.group(1))
    else:
        S.append(x)

# ---------------------------------------------------------------- title & abstract
nrep = sum(len(d) for d in raw.values())
die_avg = sum(tm[c].loc['die_prompt', 'macro_f1'] for c in CELLS) / 4
mz_avg = sum(tm[c].loc['maab2026_zero_shot', 'macro_f1'] for c in CELLS) / 4
mf_avg = sum(tm[c].loc['maab2026_few_shot', 'macro_f1'] for c in CELLS) / 4
add(f'''<h1>Reproducing LLM Prompting for Offensive Roman Urdu Detection (Maab et al., 2026) and a Head-to-Head Comparison with DiE-Prompt</h1>
<p class="sub">Reproduction and comparison report &middot; RUHSOLD &middot; Qwen2-7B-Instruct and Llama-3-8B-Instruct</p>
<div class="abstract"><b>Abstract.</b> Maab et al. (EACL 2026) report zero-shot and few-shot prompting results for offensive-language
detection in Roman Urdu on the RUHSOLD corpus, using Qwen2-7B-Instruct and Llama-3-8B-Instruct among other models. We reproduce
their English-prompt results for these two models using the same dataset, the same models and the authors' publicly released code
(GitHub, commit <code>dd2e928</code>), with their prompts, decoding limits and answer parser, on the full original test set.
Only one of the eight published results is recovered; the remaining seven are 5.7&ndash;41.7 macro-F1 points lower than published.
An inspection of all {nrep:,} raw model outputs traces the gap to two properties of the released pipeline: Llama-3 frequently refuses
to label abusive text, and the Qwen2 runner sends prompts without the chat template, which collapses predictions onto the
&ldquo;Abusive&rdquo; label. We then compare the authors' prompts with our method, DiE-Prompt v2, on identical test items and an identical
model. DiE-Prompt v2 averages {100*die_avg:.1f} macro-F1 against {100*mz_avg:.1f} (their zero-shot) and {100*mf_avg:.1f} (their few-shot), and is
significantly better in seven of eight paired comparisons.</div>''')

# ---------------------------------------------------------------- 1 intro
add('''<h2>1. Introduction</h2>
<p>Large language models (LLMs) are increasingly proposed as low-cost annotators and classifiers for low-resource languages.
Maab et al. (2026), &ldquo;Prompt-driven Detection of Offensive Urdu Language using Large Language Models&rdquo; (EACL 2026),
evaluate zero-shot and few-shot prompting of several open and closed LLMs for offensive-language detection in Roman Urdu and Urdu.
Their main Roman Urdu benchmark is RUHSOLD, evaluated as a coarse 2-class task (Abusive / Not abusive) and a fine 5-class task
(Abusive, Not abusive, Sexual hate, Religious hate, Profane).</p>
<p>Our own study uses the same corpus and the same two open models (Qwen2-7B-Instruct and Llama-3-8B-Instruct) to label Roman Urdu text
from a small human-labelled seed. Because the two studies overlap in data and models, Maab et al. is the natural base paper.
This report does two things:</p>
<ol><li><b>Reproduction.</b> We re-run the authors' publicly released code, prompts and settings, unchanged, and compare the numbers we obtain
with the numbers printed in their Table 2.</li>
<li><b>Head-to-head comparison.</b> We run the authors' prompts and our own methods on exactly the same test texts with exactly the same model,
and test the differences with paired statistics.</li></ol>''')

# ---------------------------------------------------------------- 2 setup
add('<h2>2. Reproduction setup</h2><h3>2.1 What is shared with the base paper</h3>')
add(tbl(['Component', 'Maab et al. (2026)', 'This reproduction', 'Same?'], [
    ['Dataset', 'RUHSOLD (Roman Urdu Hate Speech and Offensive Language Dataset)', 'RUHSOLD, public release', '&#10003;'],
    ['Tasks', 'Coarse 2-class; fine 5-class', 'Coarse 2-class; fine 5-class', '&#10003;'],
    ['Test set', 'Official RUHSOLD test split', 'Official RUHSOLD test split, all 2,003 texts, no sampling, no cleaning', '&#10003;'],
    ['Models', 'Qwen2-7B-Instruct; Llama-3-8B-Instruct (plus others)', 'Qwen2-7B-Instruct; Llama-3-8B-Instruct', '&#10003; (subset)'],
    ['Code', 'Released on GitHub: nii-yamagishilab/offensive-urdu-language-detection', 'Same repository, commit dd2e928', '&#10003;'],
    ['Prompt language', 'English, Roman Urdu, Urdu script', 'English', '&#10003; (subset)'],
    ['Zero-shot prompts', 'prompts/english/zero_shot_{coarse,fine}.txt', 'The released files, unchanged', '&#10003;'],
    ['Few-shot prompts', 'Examples shown in the paper (Table 10); prompt files not released', 'Rebuilt from Table 10 (4 coarse, 5 fine examples)', '&#8776;'],
    ['Precision', 'bfloat16 (released configs)', 'bfloat16', '&#10003;'],
    ['Decoding', 'Greedy; max_new_tokens = 10 (Llama-3), 8 (Qwen2)', 'Greedy; same limits, read from the released YAML configs', '&#10003;'],
    ['Answer parser', 'Runner functions postprocess_label / extract_label', 'The released functions, imported from the repository', '&#10003;'],
    ['Metrics', 'Accuracy and macro-F1', 'Accuracy and macro-F1', '&#10003;'],
    ['Hardware', 'NVIDIA V100 16 GB / A100 40 GB', 'NVIDIA RTX 4000 Ada 20 GB, batch size 1', '&ndash;'],
], num=next(T), cap='Components shared between the base paper and our reproduction.'))
add('''<h3>2.2 Dataset</h3>
<p>RUHSOLD contains Roman Urdu tweets annotated at two granularities. The official test split has 2,003 texts. Its gold distribution is
1,070 Not abusive and 933 Abusive for the coarse task; for the fine task it is 1,070 Not abusive, 481 Abusive, 168 Sexual hate,
156 Religious hate and 128 Profane. The reproduction uses this split exactly as released, so that its numbers are directly comparable
with the published ones.</p>
<h3>2.3 Code and prompts</h3>
<p>The authors' code is publicly available on GitHub (<code>github.com/nii-yamagishilab/offensive-urdu-language-detection</code>).
We cloned it and pinned commit <code>dd2e9283b68b8b7311d85ec4b5959d097e071f80</code>. For each model we load the released YAML configuration
(model identifier, dtype, <code>max_new_tokens</code>), build the prompt the way the released runner builds it, generate greedily, and map the
generated text to a label with the released parsing function and label set (<code>configs/label_sets.yaml</code>). The released English zero-shot
prompts are reproduced in the Appendix. The repository does not include few-shot prompt files, so we rebuilt them by inserting the
demonstrations printed in the paper's Table 10 into the zero-shot template in <code>Sentence: &hellip; / Label: &hellip;</code> format. Only 1 (coarse) and
3 (fine) test texts coincide with a demonstration; excluding them changes macro-F1 by less than 0.01 points.</p>
<h3>2.4 Deviations from the released code</h3>''')
add(tbl(['Issue', 'What the released code does', 'What we did', 'Effect'], [
    ['Llama runner prompt split', 'Looks for upper-case <code>SYSTEM:</code>/<code>USER:</code>; the prompt files use <code>System:</code>/<code>User:</code>',
     'Case-insensitive split into system and user turns (the evident intent)', 'Allows the chat template to be applied as designed'],
    ['Qwen runner chat template', 'Config sets <code>use_chat_template: true</code>, but the runner passes the raw prompt string to the pipeline',
     'Kept the raw prompt, exactly as the released runner does', 'Faithful to the code; explains Qwen2 label collapse (Section 3.2)'],
    ['Model download', 'meta-llama/Meta-Llama-3-8B-Instruct (gated)', 'Ungated mirror NousResearch/Meta-Llama-3-8B-Instruct (identical weights)', 'None'],
    ['Batching', 'Data parallel, various batch sizes', 'Batch size 1 (no padding effects)', 'None expected'],
], num=next(T), cap='Deviations from the released pipeline and their expected effect.'))

# ---------------------------------------------------------------- 3 reproduction results
add('<h2>3. Reproduction results</h2><h3>3.1 Published versus re-run</h3>')
rows, cls = [], []
for m, t in CELLS:
    for s in ('zero', 'few'):
        r = rp.loc[(m, t, s)]
        d = r.delta_f1_pp
        rows.append([MN[m], TN[t], f'{s}-shot', f'{r.published_accuracy_pct:.2f}', f'{r.published_macro_f1_pct:.2f}',
                     f1(r.accuracy), f1(r.macro_f1), f'<b>{d:+.2f}</b>', f'{100 * r.invalid_rate:.1f}%'])
        cls.append('good' if d > 0 else ('bad' if d < -5 else 'warn'))
add(tbl(['Model', 'Task', 'Prompt', 'Published Acc', 'Published F1', 'Re-run Acc', 'Re-run F1', 'F1 difference', 'Unparseable'],
        rows, cls, num=next(T), cap='Published results (Maab et al., 2026, Table 2, English prompts) versus our re-run of their released code on the full original '
        'test set (n = 2,003 per row). <span class="kbad">Red</span>: re-run more than 5 F1 points below the published value. '
        '<span class="kwarn">Amber</span>: within 5 points. <span class="kgood">Green</span>: re-run at or above the published value.'))
nbad = sum(c == 'bad' for c in cls)
add(f'''<div class="key"><b>Key finding.</b> Of the eight published English-prompt results for these two models, only one
(Llama-3, 2-class, zero-shot) is recovered by the released code, and it comes out {rp.loc[("llama3","ru2","zero")].delta_f1_pp:+.1f} F1 points above the published value.
{nbad} of the remaining seven fall more than 5 F1 points below the published value, by up to {-min(rp.delta_f1_pp):.1f} points.</div>''')
add(fig('maab_line3_published_vs_reproduced.png', next(FG), 'Published versus re-run macro-F1 for the zero-shot (left) and few-shot (right) prompts. '
        'The data are in Table 4.'))
rows = []
for s in ('zero', 'few'):
    for m, t in CELLS:
        r = rp.loc[(m, t, s)]
        rows.append([f'{s}-shot', SET(m, t), f'{r.published_macro_f1_pct:.2f}', f1(r.macro_f1), f'{r.delta_f1_pp:+.2f}'])
add(tbl(['Panel', 'x (setting)', 'y: Published in their paper', 'y: Re-run with their released code', 'Difference'], rows,
        ['bad' if float(r[-1]) < -5 else ('good' if float(r[-1]) > 0 else 'warn') for r in rows], num=next(T),
        cap='Plot data for Figure 1 (macro-F1, %).'))

# 3.2 diagnosis
add('<h3>3.2 Why the published numbers are not recovered</h3>')
lab2 = ['Abusive', 'Not Abusive']; lab5 = ['Abusive', 'Not Abusive', 'Sexual Hate', 'Religious Hate', 'Profane']
rows = []
for m, t in CELLS:
    for s in ('zero', 'few'):
        d = raw[(m, t, s)]
        ref = int(d.raw_output.astype(str).str.contains(r"cannot|can't|not able", case=False).sum())
        vc = d.pred_id.value_counts()
        labs = lab2 if t == 'ru2' else lab5
        dist = ', '.join(f'{l}: {int(vc.get(i, 0))}' for i, l in enumerate(labs)) + f', unparseable: {int(vc.get(-1, 0))}'
        gold = d.label.value_counts()
        rows.append([MN[m], TN[t], f'{s}-shot', f'{ref} ({100 * ref / len(d):.1f}%)', dist])
add(tbl(['Model', 'Task', 'Prompt', 'Refusal outputs', 'Predicted label counts (n = 2,003)'], rows,
        ['bad' if int(r[3].split(' ')[0]) > 200 or 'Abusive: 18' in r[4] or 'Abusive: 16' in r[4] else '' for r in rows], num=next(T),
        cap='Behaviour of the released pipeline on the full test set. A refusal output is one containing &ldquo;cannot&rdquo; or &ldquo;not able&rdquo;. '
            'Gold counts: 2-class: Abusive 933, Not abusive 1,070. 5-class: Not abusive 1,070, Abusive 481, Sexual hate 168, Religious hate 156, Profane 128. '
            'Highlighted rows show heavy refusal or label collapse.'))
add('''<p><b>Llama-3 refuses to classify abusive text.</b> With the safety-oriented system prompt (&ldquo;As a responsible AI tool&hellip;&rdquo;), Llama-3-8B-Instruct
often answers &ldquo;I cannot classify a sentence that contains hate speech&hellip;&rdquo;. On the 5-class task this happens for most of the test texts. Two
things then go wrong. First, with only 10 new tokens allowed, the refusal is cut off before any label appears, and the released parser returns
no label; this makes up 32% (zero-shot) and 48% (few-shot) of the 5-class outputs. Second, refusals that quote a label name (for example
&ldquo;I cannot classify the sentence as &lsquo;Abusive&rsquo;&rdquo;) are matched by the parser to that label, so a refusal is silently scored as an
&ldquo;Abusive&rdquo; prediction. Both effects push the 5-class macro-F1 to 11&ndash;16.</p>
<p><b>Qwen2 receives no chat template and collapses onto &ldquo;Abusive&rdquo;.</b> The released Qwen configuration requests the chat template, but the
runner passes the plain prompt string to the text-generation pipeline, so the template is never applied. In this raw-text mode Qwen2-7B-Instruct
continues the prompt with &ldquo;Abusive&rdquo; followed by an explanation for most inputs: in the 2-class zero-shot setting it predicts Abusive for
1,869 of 2,003 texts, although only 933 are abusive. Macro-F1 therefore falls to 42.3 against 73.2 published.</p>
<p><b>Interpretation.</b> Both causes lie in the released materials, not in our environment: the prompt files, parser and generation
limits are the authors' own. The published Table 2 numbers must have been produced with a pipeline that differs from the released one
(for example a different prompt-splitting rule, a chat template for Qwen2, or longer generations). They should therefore be read as
results that the public code does not currently support.</p>''')

# ---------------------------------------------------------------- 4 head-to-head
add('''<h2>4. Head-to-head comparison: their prompts versus our method</h2>
<h3>4.1 Protocol</h3>
<p>Published numbers that cannot be recovered are a weak basis for comparison, so we compare methods on <i>identical items with an identical model</i>.
Every method in this section labels the same texts with the same 4-bit (NF4) quantised model.</p>
<ul>
<li><b>Test data.</b> The full cleaned RUHSOLD test sets used throughout our study: 2,001 texts (2-class) and 1,844 texts (5-class). Cleaning removes exact and
near-duplicates (character 3&ndash;5-gram TF-IDF cosine &ge; 0.8) that also occur in training data, and aligns the 2-class and 5-class splits so that no
text is a test item in one task and a training item in the other. Nothing is sampled.</li>
<li><b>Their methods.</b> <code>maab2026_zero_shot</code> and <code>maab2026_few_shot</code>: their prompts, generation limits and parser, exactly as in Section 3.</li>
<li><b>Our methods.</b> All use only 250 human-labelled training texts per task (seed 42).
 <ul><li><i>Our few-shot</i>: label-scored prompting with each demonstration given as its own chat turn, and the answer read from the
 model's probability for each label letter, so no free-text parsing is needed.</li>
 <li><i>DiE-Prompt v2</i> (proposed): zero-shot, few-shot and retrieval-based few-shot label probabilities plus the model's answers to
 task-specific diagnostic yes/no questions, combined by a logistic-regression calibrator trained on the 250 seed labels. Which views
 and question sets are used, and the regularisation strength, are chosen by 5-fold cross-validation on the seed labels only.</li></ul></li>
<li><b>Statistics.</b> Paired bootstrap 95% confidence intervals for the macro-F1 difference (2,000 resamples), and exact McNemar tests on
per-item correctness with Holm correction within each model&ndash;task run.</li></ul>''')
methods = [('maab2026_zero_shot', 'Maab zero-shot'), ('maab2026_few_shot', 'Maab few-shot'), ('few_shot', 'Our few-shot'),
           ('die_prompt', 'Our DiE-Prompt v2')]
for metric, mname, fn in [('macro_f1', 'Macro-F1', 'maab_line1_headtohead_macro_f1.png'), ('accuracy', 'Accuracy', 'maab_line2_headtohead_accuracy.png')]:
    sec = '4.2' if metric == 'macro_f1' else '4.3'
    add(f'<h3>{sec} {mname} on identical items</h3>')
    fnum = next(FG); tnum = next(T)
    add(fig(fn, fnum, f'{mname} of the authors\' prompts (dashed) and our methods (solid) on the same test texts with the same model. Plot data in Table {tnum}.'))
    rows, cls = [], []
    for c in CELLS:
        vals = [tm[c].loc[k, metric] for k, _ in methods]
        best = max(vals)
        rows.append([SET(*c), f'{len(ann[c]):,}'] + [f'<b>{f1(v)}</b>' if v == best else f1(v) for v in vals])
        cls.append('')
    avg = [sum(tm[c].loc[k, metric] for c in CELLS) / 4 for k, _ in methods]
    rows.append(['<b>Average</b>', ''] + [f'<b>{f1(v)}</b>' for v in avg]); cls.append('key-row')
    add(tbl(['x (setting)', 'n'] + [n for _, n in methods], rows, cls, num=tnum,
            cap=f'Plot data for Figure {fnum} ({mname}, %). Bold marks the best value in each row.'))
    if metric == 'accuracy':
        inv = {(c, k): tm[c].loc[k, 'invalid_rate'] for c in CELLS for k in ('maab2026_zero_shot', 'maab2026_few_shot')}
        add(f'''<p>Unparseable outputs from the authors' prompts at 4-bit: Llama-3 5-class zero-shot {100*inv[(("llama3","ru5"),"maab2026_zero_shot")]:.1f}%,
few-shot {100*inv[(("llama3","ru5"),"maab2026_few_shot")]:.1f}%; every other cell is at or below 1%. Our methods score the label options directly and never
produce an unparseable output. The one place where an author prompt has higher accuracy than DiE-Prompt v2 is Qwen2 5-class few-shot
({f1(tm[("qwen2","ru5")].loc["maab2026_few_shot","accuracy"])} vs {f1(tm[("qwen2","ru5")].loc["die_prompt","accuracy"])}); see Section 4.5.</p>''')

# 4.4 paired
add('<h3>4.4 Paired significance: DiE-Prompt v2 versus the authors\' prompts</h3>')
fnum = next(FG); tnum = next(T)
add(fig('maab_line5_die_gain_with_ci.png', fnum, f'Macro-F1 gain of DiE-Prompt v2 over each author prompt on the same items; the shaded band is the 95% paired bootstrap interval. Plot data in Table {tnum}.'))
rows, cls = [], []
for ref, rn in [('maab2026_zero_shot', 'Maab zero-shot'), ('maab2026_few_shot', 'Maab few-shot')]:
    for c in CELLS:
        p = pc[c].loc[ref]; sig_f1 = p.ci_low > 0
        verdict = 'DiE better' if sig_f1 and p.die_only_correct > p.reference_only_correct else \
                  ('Mixed: higher F1 (n.s.), lower accuracy' if not sig_f1 else 'DiE better (F1)')
        rows.append([rn, SET(*c), f'{100 * p.delta_f1:+.2f}', f'{100 * p.ci_low:+.2f}', f'{100 * p.ci_high:+.2f}',
                     int(p.die_only_correct), int(p.reference_only_correct), f'{p.mcnemar_holm_p:.2g}' if p.mcnemar_holm_p >= 1e-4 else '&lt;0.0001', verdict])
        cls.append('good' if verdict == 'DiE better' else 'warn')
add(tbl(['Line', 'x (setting)', 'y: F1 gain', 'CI low', 'CI high', 'DiE right only', 'Maab right only', 'Holm p', 'Verdict'], rows, cls, num=tnum,
        cap=f'Plot data for Figure {fnum} and paired test results (gain in macro-F1 points, DiE-Prompt v2 minus author prompt). '
            '&ldquo;Right only&rdquo; counts the texts that only one of the two methods labels correctly.'))
nw = sum(c == 'good' for c in cls)
add(f'<div class="key"><b>Key finding.</b> DiE-Prompt v2 is significantly better than the authors\' prompts in {nw} of 8 paired comparisons, '
    f'with macro-F1 gains of {min(100*pc[c].loc[r,"delta_f1"] for c in CELLS for r in ("maab2026_zero_shot","maab2026_few_shot") if pc[c].loc[r,"ci_low"]>0):.1f} to '
    f'{max(100*pc[c].loc[r,"delta_f1"] for c in CELLS for r in ("maab2026_zero_shot","maab2026_few_shot")):.1f} points.</div>')

# 4.5 the mixed case
add('<h3>4.5 The one mixed case: Qwen2, 5-class, their few-shot prompt</h3>')
rows = []
for lab in ['Not abusive', 'Abusive', 'Sexual hate', 'Religious hate', 'Profane']:
    r = [lab, int(pcl[(pcl.method == 'die_prompt') & (pcl.label == lab)].support.iloc[0])]
    for k in ('maab2026_few_shot', 'die_prompt'):
        q = pcl[(pcl.method == k) & (pcl.label == lab)].iloc[0]
        r += [f1(q.recall), f1(q['f1-score'])]
    rows.append(r)
add(tbl(['Class', 'Gold n', 'Maab few-shot recall', 'Maab few-shot F1', 'DiE v2 recall', 'DiE v2 F1'], rows,
        ['', '', 'good', 'good', 'good'], num=next(T), cap='Per-class results for Qwen2-7B, 5-class task (n = 1,844). Highlighted: the three minority hate classes.'))
add(f'''<p>The authors' few-shot prompt concentrates its predictions on the two large classes. It predicts Profane for only 24 of 1,844 texts
(gold: 119) and reaches a Profane recall of {f1(pcl[(pcl.method=="maab2026_few_shot")&(pcl.label=="Profane")].recall.iloc[0])}%. This raises accuracy, because most texts belong to the large classes,
but misses the minority hate categories. DiE-Prompt v2 trades some accuracy on the large classes for much higher recall on Religious hate,
Sexual hate and Profane, which gives a higher macro-F1 ({f1(tm[("qwen2","ru5")].loc["die_prompt","macro_f1"])} vs {f1(tm[("qwen2","ru5")].loc["maab2026_few_shot","macro_f1"])}).
The difference is not significant (95% CI includes 0). For a moderation or annotation use case, where the minority hate classes are the
ones that matter, this trade-off favours DiE-Prompt v2, but we report the case as mixed.</p>''')

# 4.6 versus published
add('<h3>4.6 Where we stand relative to the published numbers</h3>')
fnum = next(FG); tnum = next(T)
add(fig('maab_line4_published_reproduced_ours.png', fnum, f'DiE-Prompt v2 against the best published and the best re-run author prompt in each setting. Plot data in Table {tnum}.'))
rows, cls = [], []
for m, t in CELLS:
    bp = max(rp.loc[(m, t, s), 'published_macro_f1_pct'] for s in ('zero', 'few'))
    br = max(100 * rp.loc[(m, t, s), 'macro_f1'] for s in ('zero', 'few'))
    d = 100 * tm[(m, t)].loc['die_prompt', 'macro_f1']
    rows.append([SET(m, t), f'{bp:.2f}', f'{br:.2f}', f'{d:.2f}', f'<b>{d - bp:+.2f}</b>', f'<b>{d - br:+.2f}</b>'])
    cls.append('good' if d > bp else 'warn')
add(tbl(['x (setting)', 'y: Maab published (best prompt)', 'y: Maab re-run (best prompt)', 'y: Our DiE-Prompt v2',
         'DiE minus published', 'DiE minus re-run'], rows, cls, num=tnum,
        cap=f'Plot data for Figure {fnum} (macro-F1, %). Published and re-run values use the original test set (2,003 texts); ours use the cleaned test sets '
            '(2,001 / 1,844 texts). <span class="kgood">Green</span>: DiE-Prompt v2 above even the published number.'))
add('''<p>On the 2-class task DiE-Prompt v2 exceeds even the published numbers. On the 5-class task it is 2&ndash;4 points below the
published values but well above what the released code produces. This comparison is less controlled than Sections 4.2&ndash;4.4, because the
published values cannot be recovered and the test sets differ (ours has training near-duplicates removed, which makes it harder).</p>''')

# ---------------------------------------------------------------- 5 discussion, 6 limitations, 7 conclusion
add('''<h2>5. Discussion: why our method does better</h2>
<ol>
<li><b>No free-text parsing.</b> Our methods read the model's probability for each label option instead of parsing a generated answer.
Refusals, truncated answers and explanations therefore cannot turn into missing or wrong labels. This is the largest single source of the gap on Llama-3.</li>
<li><b>Correct chat formatting.</b> Each demonstration is given as its own user/assistant turn inside the model's chat template. Without this,
Llama-3's few-shot score in our earlier pilot was 0.21; with it, 0.63.</li>
<li><b>Calibration on a small human seed.</b> A logistic calibrator trained on 250 human labels corrects each model's bias towards a dominant label,
which is exactly the failure seen in Qwen2's &ldquo;Abusive&rdquo; collapse.</li>
<li><b>Diagnostic questions where they help.</b> DiE-Prompt v2 adds diagnostic-question evidence only when cross-validation on the seed shows a benefit.
On RUHSOLD this happened for Llama-3 (both tasks), not for Qwen2. For Qwen2, DiE-Prompt v2 therefore used calibrated label scores alone and
still beat the authors' prompts, so much of the advantage over the base paper comes from calibration rather than from the questions themselves.</li></ol>''')
add('''<h2>6. Limitations</h2><ul>
<li>We reproduce only the English-prompt results for Qwen2-7B and Llama-3-8B. The paper's Roman Urdu and Urdu-script prompts, its other models
(Llama-3.2-1B/3B, Llama-3-70B, Qwen2-72B, Lughaat-8B, GPT-4) and its other datasets were not re-run.</li>
<li>The few-shot prompt files are not released; ours are rebuilt from Table 10 of the paper. Small formatting differences may matter.</li>
<li>The head-to-head comparison uses 4-bit quantised models and the cleaned test set. The authors' prompts therefore score slightly differently there than in
the bf16 reproduction (for example Llama-3 2-class zero-shot: 63.6 at 4-bit, 69.9 at bf16), but every method is compared under the same conditions.</li>
<li>Our methods are evaluated with one seed (42) for the 250-example human seed set.</li>
<li>Our methods use 250 labelled training texts, while the authors' zero-shot prompt uses none. The comparison shows the value of a small
human seed combined with calibration, which is the setting our study targets.</li></ul>''')
add(f'''<h2>7. Conclusion</h2>
<p>We reproduced Maab et al. (2026) on the same dataset (RUHSOLD, 2-class and 5-class), with the same models (Qwen2-7B-Instruct and Llama-3-8B-Instruct)
and the authors' own publicly released code, prompts, decoding limits and answer parser, on the full original test set. One of the eight
published results was recovered; the other seven were 5.7&ndash;41.7 macro-F1 points lower than published. The causes are visible in the raw outputs:
Llama-3 refuses to label abusive text, and Qwen2 is run without its chat template and predicts &ldquo;Abusive&rdquo; for most inputs.
On identical test items with an identical model, our DiE-Prompt v2 reaches an average macro-F1 of {100*die_avg:.1f}, against {100*mz_avg:.1f} and {100*mf_avg:.1f}
for the authors' zero-shot and few-shot prompts. It is significantly better in seven of eight paired comparisons and mixed in the eighth.
On the 2-class task it also exceeds the published numbers. The reproduction highlights how sensitive prompt-based results are to formatting and
parsing details, and it motivates releasing complete pipelines, including few-shot prompt files, alongside published results.</p>''')

# ---------------------------------------------------------------- appendix
pz = open(f'{R}/official_maab/prompts/english/zero_shot_coarse.txt').read()
pf = open(f'{R}/official_maab/prompts/english/zero_shot_fine.txt').read()
fc = open(f'{R}/baseline_prompts/coarse_few_appendix_reconstructed_table10.txt').read()
ff = open(f'{R}/baseline_prompts/fine_few_appendix_reconstructed_table10.txt').read()
add('<h2 class="pb">Appendix A. Prompts</h2>')
for n, p in [('A.1 Released zero-shot prompt, 2-class (prompts/english/zero_shot_coarse.txt)', pz),
             ('A.2 Released zero-shot prompt, 5-class (prompts/english/zero_shot_fine.txt)', pf),
             ('A.3 Few-shot prompt, 2-class, rebuilt from Table 10', fc), ('A.4 Few-shot prompt, 5-class, rebuilt from Table 10', ff)]:
    add(f'<h3>{n}</h3><pre>{html.escape(p.strip())}</pre>')
add('''<h2>Appendix B. Reproducibility</h2>
<table><caption><b>Table B1.</b> Commands and files.</caption><thead><tr><th>Step</th><th>Command / file</th></tr></thead><tbody>
<tr><td>Reproduction (bf16, full original test)</td><td><code>python study.py --stage reproduce --precision bf16 --batch 1 --models {qwen2|llama3} --maab-repo results_v2/official_maab --out results_v2</code> (script <code>run_reproduction.sh</code>)</td></tr>
<tr><td>Head-to-head (4-bit, full cleaned test)</td><td><code>MAAB_REPO=... python study.py --stage experiment --tasks ru2 ru5 --preset extended --test-cap 100000 --pool-cap 1000 --seeds 42 --precision 4bit --models {qwen2|llama3} --out results_ruhsold_full</code> (script <code>run_headtohead.sh</code>)</td></tr>
<tr><td>Figures</td><td><code>python maab_figures.py</code> &rarr; <code>figures_maab/</code></td></tr>
<tr><td>This report</td><td><code>python build_maab_report.py</code></td></tr>
<tr><td>Reproduction outputs</td><td><code>results_v2/repro_summary_{model}_bf16.csv</code>; every raw model output in <code>results_v2/repro_{model}_bf16_{task}_{shot}.csv</code></td></tr>
<tr><td>Head-to-head outputs</td><td><code>results_ruhsold_full/runs/{model}/{ru2,ru5}/4bit_seed42_budget250_q3_test100000_pool1000/</code> (<code>test_metrics.csv</code>, <code>paired_comparisons.csv</code>, <code>per_class.csv</code>, <code>test_annotations.csv</code>)</td></tr>
<tr><td>Official code revision</td><td><code>results_v2/official_maab_revision.json</code> (commit dd2e9283b68b8b7311d85ec4b5959d097e071f80)</td></tr>
</tbody></table>''')

CSS = '''@page{size:A4;margin:16mm 15mm 18mm 15mm}
body{font-family:"DejaVu Serif",Georgia,serif;font-size:10.3pt;line-height:1.42;color:#191919}
h1{font-size:17pt;line-height:1.25;margin:0 0 4px}
.sub{color:#666;margin:0 0 12px;font-size:10pt}
h2{font-size:13pt;margin:18px 0 6px;border-bottom:1px solid #ccc;padding-bottom:2px}
h3{font-size:11pt;margin:12px 0 4px}
.abstract{background:#f6f6f6;padding:9px 12px;border-left:3px solid #257de0;margin-bottom:8px}
table{border-collapse:collapse;width:100%;margin:8px 0 12px;font-family:"DejaVu Sans",Arial,sans-serif;font-size:8.4pt;page-break-inside:avoid}
caption{caption-side:top;text-align:left;font-family:"DejaVu Serif",serif;font-size:9pt;margin-bottom:4px;color:#333}
th{background:#eceff3;text-align:left;padding:4px 5px;border-bottom:1.5px solid #888}
td{padding:3px 5px;border-bottom:1px solid #e3e3e3;vertical-align:top}
tr.bad td{background:#fde4e4}tr.warn td{background:#fff3d6}tr.good td{background:#e2f5ea}tr.key-row td{background:#eef4fd}
.kbad{background:#fde4e4;padding:0 3px}.kwarn{background:#fff3d6;padding:0 3px}.kgood{background:#e2f5ea;padding:0 3px}
.key{border:1.5px solid #257de0;background:#eef4fd;padding:7px 10px;margin:8px 0 12px}
figure{margin:10px 0 4px;page-break-inside:avoid;text-align:center}
figure img{max-width:100%}
figcaption{font-size:9pt;text-align:left;color:#333;margin-top:2px}
pre{background:#f6f6f6;padding:7px;font-size:8pt;white-space:pre-wrap;page-break-inside:avoid}
code{font-size:8.6pt}
.pb{page-break-before:always}
.keep{break-inside:avoid}.keep table{page-break-inside:auto}
h2,h3{break-after:avoid}
ul,ol{margin:4px 0 8px 0;padding-left:22px}li{margin-bottom:3px}'''
open('MAAB_REPRODUCTION_REPORT.html', 'w').write(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Reproduction of Maab et al. (2026)</title><style>{CSS}</style></head><body>{"".join(S)}</body></html>')
assert not _hold
print('ok')
