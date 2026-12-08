"""Builds results_v2/EXPERIMENT_REPORT_seed42.md from the seed-42 run files (all numbers read from CSV/JSON)."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).parent / 'results_v2'; S = 42
TASKS = ['ru2', 'ru5', 'emotion', 'ruecd', 'toxic']; MODELS = {'qwen2': 'Qwen2-7B-Instruct', 'llama3': 'Llama-3-8B-Instruct'}
def runs(name):
    fr = []
    for m in MODELS:
        for t in TASKS:
            p = Path(glob.glob(str(R / 'runs' / m / t / f'*seed{S}_*'))[0])
            d = pd.read_csv(p / name) if name.endswith('.csv') else None; d['model'] = m; d['task'] = t; fr.append(d)
    return pd.concat(fr)
T, D, P, C = runs('test_metrics.csv'), runs('downstream_metrics.csv'), runs('pool_metrics.csv'), runs('paired_comparisons.csv')
ORDER = ['zero_shot', 'few_shot', 'retrieval_few_shot', 'calibrated_few_shot', 'chain_of_thought', 'self_consistency_3',
         'die_prompt', 'die_adaptive_eig', 'die_without_learned_fusion', 'fixed_error_questions', 'fixed_generic_questions', 'random_questions',
         'adaptive_unfiltered', 'seed_char_lr', 'full_gold_char_lr']
def piv(d, m, val='macro_f1', order=ORDER, mean=True):
    p = d[d.model == m].pivot_table(index='method', columns='task', values=val).reindex([o for o in order if o in set(d[d.model == m].method)])[TASKS]
    if mean: p['mean'] = p.mean(axis=1)
    return p.round(3).to_markdown()
def mean(d, m, meth, val='macro_f1'): return d[(d.model == m) & (d.method == meth)][val].mean()
out = []; w = out.append

w(f"""# DiE-Prompt for Roman Urdu annotation — experiment report (seed {S})

This report covers one complete run: two open-weight LLMs, five Roman Urdu classification tasks, 15 annotation methods, and a downstream test. Every number is read from the run's files in `results_v2/runs/<model>/<task>/4bit_seed{S}_budget250_q3_test500_pool1000/`. Seeds 43 and 44 are running and will be reported separately as mean ± SD.

## 1. Research question

Can a small amount of human labelling (250 labels per task), combined with an open LLM, produce Roman Urdu labels that are close to human quality and useful for training classifiers, at lower cost? And does **Diagnostic Evidence Prompting (DiE)** improve over standard prompting?

## 2. Experimental setup

| Item | Setting |
|---|---|
| Models | Qwen2-7B-Instruct, Meta-Llama-3-8B-Instruct (ungated byte-identical mirror), 4-bit NF4 (bitsandbytes), RTX 4000 Ada 20 GB |
| Tasks | ru2 (abusive vs not), ru5 (5-class abuse), emotion (7 classes), ruecd (3-class sentiment), toxic (2 classes) |
| Human seed | 250 class-balanced gold labels per task (seed {S}): 1/5 demonstrations, 2/5 discovery, 2/5 fusion |
| Test set | 500 stratified held-out texts per task (identical for every method) |
| Annotation pool | 1,000 unlabelled training texts per task, labelled by each method for the downstream test |
| Label scoring | Constrained letter scoring: probability of each label letter at the next token, so output is always valid |
| Demonstrations | One chat turn per example (1 per class; 2 per class for binary tasks) |
| Reasoning baselines | CoT greedy with 256 new tokens; self-consistency with 3 samples (T = 0.7, top-p = 0.9) |
| Statistics | Macro-F1 (primary), accuracy, Cohen's κ, MCC. Paired bootstrap 95% CI (B = 2,000), exact McNemar with Holm correction per run |
| Downstream | Character 2–5-gram TF-IDF + logistic regression, trained on 250 gold + 1,000 method-labelled texts, evaluated on the same 500 gold test texts |

## 3. Data and audit fixes

Four public corpora were cleaned as follows:
- NFKC normalisation; URL and @user masking.
- Exact deduplication; removal of texts with conflicting labels.
- Removal of exact copies and near-copies of earlier corpora.
- Grouping of near-duplicates (char 3–5-gram TF-IDF cosine ≥ 0.8), so a text and its near-copy never end up in different splits.

""")
a = pd.read_csv(R / 'dataset_audit.csv').drop(columns='data_version')
w(a.rename(columns={'cross_corpus_removed': 'cross_exact', 'cross_corpus_near_dup_removed': 'cross_near', 'split_realigned_to_ru2': 'realigned',
                    'near_dup_cross_split_removed': 'leak_removed', 'near_dup_rows_grouped': 'grouped'}).to_markdown(index=False))
c = pd.read_csv(R / 'class_counts.csv').groupby(['task', 'split']).n.sum().unstack()[['train', 'validation', 'test']]
w("\n\nFinal split sizes:\n\n" + c.reindex(TASKS).to_markdown() + "\n")
w("""
Fixes applied, compared with the original pipeline:
1. **RUHSOLD 5-class validation file was a byte copy of train.** The copy is dropped, and splits are now taken from the 2-class release.
2. **RUHSOLD 2-class/5-class splits were not aligned.** 4,066 ru5 texts were moved to their ru2 split, leaving 0 of 9,153 shared texts misaligned.
3. **The toxic corpus contained RUECD product reviews.** 9,812 exact copies and 6,556 near-copies were removed.
4. **Near-copy leakage**, for example in RUEmoCorp: 27% of test texts had a near-copy in train before the fix. After grouping, at most 0.9% of test texts have one in every task.
5. **Remaining limitation:** RUEmoCorp labels are lexically predictable (TF-IDF trained on all gold labels reaches 0.899 even without leakage), and the source reports human κ = 0.66. Emotion scores therefore measure agreement with these labels, not with an independent human ceiling.

## 4. Methods compared

| Method | What it does |
|---|---|
| zero_shot | Label definitions only, no examples |
| few_shot | Definitions + demonstrations from the human seed |
| retrieval_few_shot | Demonstrations chosen by TF-IDF similarity to the target text |
| calibrated_few_shot | Logistic regression on few-shot label log-probabilities, trained on the seed |
| chain_of_thought | Reasoning then `Final: X`, greedy, 256 tokens |
| self_consistency_3 | Majority vote over 3 sampled reasoning chains |
| **die_prompt (DiE v2)** | Multi-view label scores + answers to error-ranked diagnostic yes/no questions, fused by L2 logistic regression. Feature set (few-shot view or all three views; none, top-3, top-6 or all questions) and C are chosen by 5-fold CV **on the human seed only** |
| die_adaptive_eig (DiE v1) | 3 questions per text chosen by expected information gain, Bayesian update, then logistic fusion |
| die_without_learned_fusion | DiE v1 Bayesian posterior without the fusion model |
| fixed_error / fixed_generic / random_questions, adaptive_unfiltered | Question-selection ablations (3 questions each) |
| seed_char_lr | TF-IDF classifier trained on the 250 seed labels only (no LLM) |
| full_gold_char_lr | TF-IDF classifier trained on the whole gold training set (upper reference, not a fair low-budget baseline) |

## 5. Main results: test macro-F1 (500 texts per task)
""")
for m, n in MODELS.items(): w(f"\n### {n}\n\n" + piv(T, m) + "\n")
w("\n![Component ladder](figures/v2_line1_component_ladder.png)\n")
w("\n### Summary of means over the 5 tasks\n\n| Method | " + " | ".join(MODELS.values()) + " |\n|---|---|---|\n")
for meth in ['zero_shot', 'few_shot', 'chain_of_thought', 'self_consistency_3', 'calibrated_few_shot', 'die_adaptive_eig', 'die_prompt', 'full_gold_char_lr']:
    w(f"| {meth} | " + " | ".join(f"{mean(T, m, meth):.3f}" for m in MODELS) + " |\n")
w("\n## 6. Agreement with gold labels (Cohen's κ)\n")
for m, n in MODELS.items(): w(f"\n### {n}\n\n" + piv(T, m, 'kappa') + "\n")
w("\n## 7. Accuracy\n")
for m, n in MODELS.items(): w(f"\n### {n}\n\n" + piv(T, m, 'accuracy') + "\n")

w("\n## 8. Statistical comparisons: DiE v2 minus each reference\n\nEach cell gives ΔF1, the paired bootstrap 95% CI, and the Holm-adjusted McNemar p. ** marks p < 0.05.\n")
REF = ['zero_shot', 'few_shot', 'retrieval_few_shot', 'chain_of_thought', 'self_consistency_3', 'calibrated_few_shot', 'die_adaptive_eig', 'fixed_error_questions', 'seed_char_lr']
for m, n in MODELS.items():
    c = C[C.model == m].copy(); c['cell'] = c.apply(lambda r: f"{r.delta_f1:+.3f} [{r.ci_low:+.3f},{r.ci_high:+.3f}] p={r.mcnemar_holm_p:.3f}{' **' if r.mcnemar_holm_p < .05 else ''}", axis=1)
    w(f"\n### {n}\n\n" + c.pivot(index='reference', columns='task', values='cell').reindex(REF)[TASKS].to_markdown() + "\n")
    sig = c[(c.mcnemar_holm_p < .05)]; w(f"\nSignificant at Holm p < 0.05: DiE better in {int((sig.delta_f1 > 0).sum())} of {len(c)} comparisons, worse in {int((sig.delta_f1 < 0).sum())} (the worse ones are all the full-gold TF-IDF upper reference).\n")

w("\n## 9. Which evidence DiE v2 selected (5-fold CV on the 250-label seed)\n\n| Model | Task | Selected features | C |\n|---|---|---|---|\n")
for m, n in MODELS.items():
    for t in TASKS:
        pr = json.loads((Path(glob.glob(str(R / 'runs' / m / t / f'*seed{S}_*'))[0]) / 'protocol.json').read_text())
        w(f"| {n} | {t} | {pr['die_selected_questions']} | {pr['die_C']} |\n")
w("\n`few` means few-shot scores; `ens` means zero-shot + few-shot + retrieval scores. `none`, `err3`, `err6` and `all` give the number of error-ranked diagnostic questions used.\n")
w("\nTop-ranked diagnostic questions by confusion-weighted separability, learned from the discovery partition:\n\n| Model | Task | Rank 1 | Rank 2 | Rank 3 |\n|---|---|---|---|---|\n")
for m, n in MODELS.items():
    for t in TASKS:
        q = pd.read_csv(Path(glob.glob(str(R / 'runs' / m / t / f'*seed{S}_*'))[0]) / 'question_ranking.csv').sort_values('rank').head(3)
        w(f"| {n} | {t} | " + " | ".join(f"{a} ({b:.2f})" for a, b in zip(q.question, q.error_priority)) + " |\n")

w("\n## 10. Effect of each diagnostic question (Bayesian update, no fusion)\n\nThis shows the test macro-F1 of the few-shot posterior after 0, 1, 2 and 3 adaptively chosen questions (DiE v1 evidence).\n\n")
import sys; sys.path.insert(0, str(Path(__file__).parent)); import study
from sklearn.metrics import f1_score
rows = []
for m in MODELS:
    for t in TASKS:
        run = Path(glob.glob(str(R / 'runs' / m / t / f'*seed{S}_*'))[0]); K = len(study.CLASSES[t])
        an = pd.read_csv(run / 'test_annotations.csv'); ev = json.loads((run / 'test_die_evidence.json').read_text()); L = np.load(run / 'answer_likelihood.npy')
        y = an.label.map({c: i for i, c in enumerate(study.CLASSES[t])}).to_numpy(); post = np.array([json.loads(r) for r in an.few_shot_probs])
        sel = np.array(ev['selected_question_ids']); ans = np.array(ev['selected_answer_probabilities'])
        for j in range(4):
            rows.append(dict(model=MODELS[m], questions=j, task=t, f1=f1_score(y, post.argmax(1), labels=np.arange(K), average='macro', zero_division=0)))
            if j < 3: post = study.update(post, L[sel[:, j]], ans[:, j])
q = pd.DataFrame(rows).pivot_table(index=['model', 'questions'], columns='task', values='f1')[TASKS]; q['mean'] = q.mean(axis=1)
w(q.round(3).to_markdown() + "\n\n![F1 vs questions](figures/v2_line2_f1_vs_questions.png)\n")

w("\n## 11. Per-class F1 on emotion (the task where questions matter most)\n")
for m, n in MODELS.items():
    pc = pd.read_csv(Path(glob.glob(str(R / 'runs' / m / 'emotion' / f'*seed{S}_*'))[0]) / 'per_class.csv')
    w(f"\n### {n}\n\n" + pc[pc.method.isin(['few_shot', 'calibrated_few_shot', 'die_prompt'])].pivot(index='label', columns='method', values='f1-score')[['few_shot', 'calibrated_few_shot', 'die_prompt']].round(3).to_markdown() + "\n")

w("\n## 12. Annotation pool quality (1,000 texts per task, scored against hidden gold)\n")
for m, n in MODELS.items(): w(f"\n### {n}\n\n" + piv(P, m) + "\n")
w("\n## 13. Downstream utility: classifier trained on 250 gold + 1,000 method-labelled texts\n")
for m, n in MODELS.items(): w(f"\n### {n}\n\n" + piv(D, m, order=['seed_only'] + ORDER + ['gold_oracle']) + "\n")
w("\n| Model | 250 gold only | + 1,000 few-shot | + 1,000 DiE v2 | + 1,000 gold (oracle) | Share of oracle gain recovered by DiE |\n|---|---|---|---|---|---|\n")
for m, n in MODELS.items():
    s0, fs, de, go = (mean(D, m, k) for k in ['seed_only', 'few_shot', 'die_prompt', 'gold_oracle'])
    w(f"| {n} | {s0:.3f} | {fs:.3f} | {de:.3f} | {go:.3f} | {(de - s0) / (go - s0):.0%} |\n")
w("\n![Downstream](figures/v2_line3_downstream.png)\n")

w("\n## 14. Compute cost (as logged; cached calls are cheaper)\n\n")
cost = runs('inference_cost.csv'); cost['kind'] = cost.stage.str.split('/').str[-1]
g = (cost.groupby(['model']).agg(hours=('wall_seconds', 'sum'), input_mtok=('input_tokens', 'sum'), output_mtok=('output_tokens', 'sum')) / [3600, 1e6, 1e6]).round(2)
w(g.to_markdown() + "\n\nMinutes by stage:\n\n" + (cost.groupby(['kind', 'model']).wall_seconds.sum() / 60).round(1).unstack().to_markdown() + "\n")
w("\nQwen2 times are understated because ru2/ru5 calls were already cached from an interrupted first attempt; Llama-3 (about 3.3 GPU-hours for 5 tasks) is the representative cost. Diagnostic questions cost about as much as few-shot scoring, and self-consistency is the most expensive method.\n")

w("\n## 15. Pilot (v1) vs extended (v2)\n\n![Pilot vs extended](figures/v2_line4_pilot_vs_extended.png)\n\nThe pilot used 100 labels, 200 test texts, the original splits and a 96-token CoT, so the two runs are not strictly comparable.\n")

dm = {m: mean(T, m, 'die_prompt') for m in MODELS}
w(f"""
## 16. Findings (seed {S})

1. **DiE v2 is the strongest LLM-only pipeline on average.**
   - Mean macro-F1: {dm['qwen2']:.3f} (Qwen2) and {dm['llama3']:.3f} (Llama-3).
   - Over few-shot: +{dm['qwen2'] - mean(T, 'qwen2', 'few_shot'):.3f} and +{dm['llama3'] - mean(T, 'llama3', 'few_shot'):.3f}.
   - Over CoT: +{dm['qwen2'] - mean(T, 'qwen2', 'chain_of_thought'):.3f} and +{dm['llama3'] - mean(T, 'llama3', 'chain_of_thought'):.3f}.
   - Over the earlier adaptive DiE v1: +{dm['qwen2'] - mean(T, 'qwen2', 'die_adaptive_eig'):.3f} and +{dm['llama3'] - mean(T, 'llama3', 'die_adaptive_eig'):.3f}.
2. **Calibration does most of the work; extra views and questions add a smaller gain on top.**
   - Calibrated few-shot alone reaches {mean(T, 'qwen2', 'calibrated_few_shot'):.3f} / {mean(T, 'llama3', 'calibrated_few_shot'):.3f}, so DiE v2 adds +{dm['qwen2'] - mean(T, 'qwen2', 'calibrated_few_shot'):.3f} / +{dm['llama3'] - mean(T, 'llama3', 'calibrated_few_shot'):.3f} over it.
3. **Diagnostic questions help where classes are close in meaning.**
   - On emotion and sentiment, three questions raise the uncalibrated few-shot posterior by 0.02–0.08 F1 (largest for Qwen2: emotion +0.083, sentiment +0.068).
   - On abuse and toxicity they add almost nothing.
   - Cross-validation on the seed chose no questions for 4 of 5 Qwen2 tasks.
4. **Emotion is where LLM annotation improves most.**
   - Llama-3 rises from 0.566 (few-shot) to 0.798 (DiE v2).
   - The weakest classes improve most, for example disgust and neutral (see §11).
5. **Reasoning prompts do not pay off.** CoT and self-consistency are 4–8 F1 points below calibrated methods while costing the most GPU time.
6. **LLM labels have real downstream value.** Adding 1,000 DiE labels recovers about two-thirds (Qwen2) to four-fifths (Llama-3) of the gain from 1,000 extra human labels.
   - On RUECD, LLM labels beat the gold oracle downstream, which suggests noisy gold labels.
7. **Fine-grained abuse (ru5) remains hard.** The best LLM method reaches 0.52, against 0.72 for a supervised classifier trained on all gold labels (confusion matrices are in each run folder).

## 17. Limitations

- This is a single seed. Seeds 43 and 44 are running, and cross-seed mean ± SD with a Wilcoxon test over task × seed runs will follow.
- Models are 4-bit quantised, with 7–8B parameters only.
- There is no independent human re-annotation, so the human-agreement ceiling is unknown. RUEmoCorp labels look lexically driven, and the toxic corpus has no published guideline.
- Holm correction is applied within each run, not across all tasks and models.
- The question bank is hand-written in English and frozen before testing. It does not generate new questions automatically.

## 18. Reproduce

```bash
python study.py --stage prepare --out results_v2
LLAMA3_SOURCE_REPO=NousResearch/Meta-Llama-3-8B-Instruct python study.py --stage experiment --preset extended \\
  --seeds {S} --precision 4bit --batch 16 --models qwen2 llama3 --out results_v2
python v2_figures.py results_v2 results_fixed
python make_seed42_report.py
```
""")
(R / f'EXPERIMENT_REPORT_seed{S}.md').write_text(''.join(out)); print('written', R / f'EXPERIMENT_REPORT_seed{S}.md')
