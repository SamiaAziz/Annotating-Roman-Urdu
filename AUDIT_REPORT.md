# Methodology audit: DiE-Prompt for LLM annotation of Roman Urdu

Audited: `study.py`, `Run_DiE_Prompt_Colab.ipynb` and `README.md`, all dated 2026-12-02.
Executed: the notebook's `prepare` and `experiment --preset pilot` stages with real GPU inference, run locally on an NVIDIA RTX 4000 Ada (20 GB) in 4-bit NF4. Two full runs: `results/` used the original prompt, and `results_fixed/` used the corrected few-shot prompt (see 4.0). **All numbers below come from `results_fixed/` unless marked otherwise.**
Models: Qwen2-7B-Instruct and Meta-Llama-3-8B-Instruct.

> **Scope of the evidence.** These are **pilot** numbers: 200 test and 300 pool texts per task, one seed, and a 100-label human budget. They show how the method behaves and expose design problems. They are **not** paper results. The notebook's `conference` preset (full test sets, 2,000-text pool, 2 budgets × 3 seeds) would take about 2 GPU-days per model for each budget/seed configuration on this GPU. Self-consistency alone runs at about 38 generations/min.

Severity: **[C] critical**: a reviewer would reject, or the headline claim is unsupported. **[M] major**: must be fixed or disclosed. **[m] minor**.

---

## 0. Changes I made to make the code run

| Change | Why |
|---|---|
| `raw_ru()`: if `task_2_validation.tsv` is byte-identical to `task_2_train.tsv`, drop it and carve a stratified 10% validation split from train (seed 42) | The upstream RUHSOLD repo ships the fine-grained validation file as an **exact copy of train** (identical md5 `256f96dc…`). Dedup gives validation priority over train, so train became empty and `prepare` crashed with `ru5/train: missing class`. |
| `Backend`: optional `LLAMA3_SOURCE_REPO` env var | Loads `NousResearch/Meta-Llama-3-8B-Instruct` with no token. All 4 safetensors SHA-256 hashes, `tokenizer.json`, `tokenizer_config.json`, `config.json` and `generation_config.json` were verified identical to `meta-llama/…` via the Hub API. The canonical model id is still what gets recorded. |
| `messages()`: optional `DIE_DEMO_FORMAT=chat` env var | Puts each demonstration in its own user/assistant turn. This fixes the bug in 4.0. The default is unchanged, so the original behaviour stays reproducible. |

The original file is kept as `study_original.py`. `requirements.txt` and `test_study.py`, which the README and notebook reference, are **missing from the folder**, so the "nine unit tests" could not be run.

---

## 1. Ground-truth validity: what the LLM is scored against

**[C] 1.1 RUEmoCorp labels are not a credible human gold standard.**
- The dataset card lists `annotations_creators: expert-generated, machine-generated`.
- The authors' human inter-annotator agreement is Fleiss κ = 0.66 on 700 items, and 15.9% of those items had *no majority*.
- Yet their XLM-R model reports macro-F1 = 0.99, and in this run a **character TF-IDF + logistic regression gets 0.905 macro-F1**.
- A bag-of-character-n-grams model cannot beat 4-annotator human agreement by that margin on 7 emotions unless the released labels are lexically predictable. That points to keyword-driven or model-assisted labelling, or to selection artefacts: the card says the 28K items were picked for "sufficient emotional signal" and "approximate class balance".
- Consequence: low LLM agreement on `emotion` may reflect label artefacts rather than annotation errors. "LLM matches human annotators" cannot be claimed against this set.
- Fix: report the human-agreement ceiling next to every LLM score, and treat emotion as a secondary task unless its human-only labels can be verified.

**[C] 1.2 The Roman Urdu Toxic Corpus is partly a relabelled copy of RUECD, and its labelling is undocumented.**
- The HF dataset card contains only a license line.
- **9,443 toxic-corpus texts are exact matches of RUECD texts.** On those shared texts, the toxic corpus labels **733 negative product reviews "toxic"**, compared with 81 neutral and 20 positive ones.
- That pattern suggests sentiment leaking into the toxicity labels, which is a construct-validity problem.
- Consequence: "toxic" does not follow a known annotation guideline, so the LLM label definition you wrote ("Toxic or abusive language… as defined by the corpus") cannot match it.
- Fix: obtain the PURUTT annotation guideline and agreement figures, or drop the corpus.

**[M] 1.3 The pilot hints at noisy gold labels.**
- On `toxic`, downstream classifiers trained on LLM labels (CoT 0.847, DiE without fusion 0.851) **beat the one trained on true gold labels (0.797)**.
- With n=200 this may be noise, but it is the signature of noisy gold labels.
- Fix: a blinded human re-annotation of a few hundred items (the README already recommends one) is required before any "LLM ≈ human" claim.

**[M] 1.4 The question the paper claims to answer is never measured.**
- "LLMs annotate instead of humans to reduce cost" requires comparing the LLM's agreement with gold to **a second human's agreement with gold**: the inter-annotator κ for each dataset. Without that ceiling, κ = 0.59 is uninterpretable.
- It also requires a cost model: $ per label for humans vs GPU-hours, plus the human seed budget the method itself consumes.
- Currently `inference_cost.csv` logs tokens and seconds only, and wall-clock times are distorted by cache hits (see 5.3).

**[M] 1.5 Pre-training contamination is not addressed.**
- RUHSOLD (2020), RUECD and the HF corpora were public on GitHub/HF before the Qwen2 and Llama-3 data cutoffs.
- Fix: add a contamination probe, such as completion or membership tests on test texts, or at least disclose this as a limitation.

## 2. Data pipeline

**[M] 2.1 Cross-corpus deduplication changes the benchmarks for no stated reason.**
- `prepare()` removes **10,051 rows (13.8%) from toxic** and **1,309 from RUECD** because they also appear in an earlier corpus.
- No method ever trains on one corpus and tests on another, so this removal guards against nothing. It does skew the toxic class balance (it removes mostly non-toxic RUECD reviews) and makes results non-comparable with published numbers for these corpora.
- Either justify it (for example, a planned cross-domain experiment) or deduplicate within each task only, and report the overlap as a finding.

**[M] 2.2 The RUHSOLD coarse (ru2) and fine (ru5) releases use different, unaligned splits.**
- **1,431 coarse-task test texts appear in the fine-task train file**, and 1,429 fine-task test texts appear in the coarse-task train file.
- Run separately this does not leak. But any use of one task's labels for the other (shared seeds, reused demonstrations, combined claims about "RUHSOLD") would leak.
- The README treats them as "sharing records", but the record-to-split mapping is not shared.

**[M] 2.3 The validation split is created but never used.**
- `run_task` assigns `val` and never reads it.
- Every design constant is hard-coded with no stated tuning procedure: question budget k=3, the allowed-question pool of 2k, the 1/5 demo / 2/5 discovery / 2/5 fusion split, LR C=1, 96 generation tokens, temperature 0.7, 3 self-consistency samples, the label definitions, and the question banks.
- The README says "all choices in the main protocol are fixed before testing". Nothing in the code enforces or records that.
- Use validation to select these settings, and commit (pre-register) the configuration before the test run.

**[m] 2.4 Splits differ from the authors' official ones.** RUEmoCorp's authors describe their own train/val/test splits, and the code uses a new 80/10/10 split. This is disclosed in the README, but results are then not comparable with the dataset paper.

**[m] 2.5 Label conflicts are resolved by deletion.** Ambiguous items are removed (191 in RUECD, 31 in toxic). This makes the test set easier than real annotation conditions and should be reported.

## 3. The method itself (DiE-Prompt)

**[C] 3.1 The pilot does not support the core claim (adaptive information-gain question selection).**

Mean test macro-F1 over 5 tasks (corrected prompt):

| Variant | Qwen2 | Llama-3 |
|---|---|---|
| **fixed_error_questions** (same 3 top-ranked questions for every text) | **0.677** | 0.676 |
| die_prompt (adaptive EIG over top-6) | 0.668 | 0.678 |
| adaptive_unfiltered (adaptive over all 10) | 0.668 | 0.675 |
| fixed_generic_questions (first 3 questions of the bank) | 0.667 | 0.676 |
| calibrated_few_shot (**no questions at all**) | 0.668 | **0.680** |
| random_questions | 0.647 | 0.653 |
| few_shot | 0.633 | 0.634 |

- **None of the 20 contrasts of DiE vs calibrated few-shot or vs fixed-error questions (2 models × 5 tasks × 2 baselines) is significant** after Holm-adjusted McNemar. The point estimates go in both directions (−0.045 to +0.037).
- On ru2, DiE's predictions are identical to adaptive-unfiltered for both models. They differ from fixed-error questions on 0 items (Qwen2) and 3 items (Llama-3), and from calibrated few-shot on only 4 of 200 items for each model.
- DiE's whole gain over plain few-shot (+0.035 / +0.044 mean) is matched by **calibrated few-shot, which asks no questions**. The gain comes from a learned recalibration of the label probabilities, not from the diagnostic questions, and not from adaptive selection.
- This is the ablation reviewers will look for, and right now it would sink the paper. The full-scale run has to show adaptive EIG beating both fixed-error questions and calibrated few-shot, or the contribution needs reframing.

**[C] 3.2 The learned fusion model is under-identified at realistic budgets.**
- The fusion LR has K + 3Q + Q features: 45 for ru5 and 55 for emotion.
- At the pilot budget of 100 it is trained on **8 examples per class (ru5)** or **6 per class (emotion)**.
- Result on ru5 with Llama-3: DiE 0.423 vs **0.480 without learned fusion**.
- With the original prompt, Qwen2 ru5 showed the same thing: DiE 0.357 vs 0.429 without fusion, and calibrated few-shot (0.324) fell below uncalibrated few-shot (0.414).
- The method's benefit is therefore budget-dependent and can be negative. Report learning curves over budget, and regularise or simplify the fusion (fewer features, or only the selected answers rather than all Q×3 slots).

**[M] 3.3 The answer-likelihood table L is estimated from very few examples.** It is estimated from 6–20 discovery items per class, smoothed with Dirichlet +1. The question ranking and the per-item EIG both depend on it, so it is unstable across seeds.
- Report the rank stability of `question_ranking.csv` across seeds (for example, Kendall τ).
- For ru2, the retained set excluded "threaten harm" and "explicit vulgar language", which are central to the abuse definition. That is a sign of noisy ranking.

**[M] 3.4 Class-balanced seed vs natural test distribution (label shift).**
- `balanced()` draws equal labels per class, while the test sets keep natural priors: toxic is 80/20, and ru5 is 53% "Not abusive" with ~6–8% minority classes.
- The fusion and calibration LRs (with `class_weight='balanced'`) learn balanced priors. That inflates macro-F1 relative to accuracy and shifts label frequencies in the annotated pool, which then propagates to downstream training.
- Balanced acquisition also assumes you already know the labels, which is impossible for a real unlabelled pool.
- Report label-distribution error of the annotated pool, and either apply prior correction or use random seed acquisition as the main protocol.

**[M] 3.5 The conditional-independence assumption and Jeffrey updating are heuristic.** The README admits this. The diagnostic questions are strongly correlated (insult / contempt / hostility), so the sequential posterior double-counts evidence. Report posterior calibration (ECE or NLL) for `die_without_learned_fusion`.

**[m] 3.6 The "generic" question baseline is just the first k questions of a hand-ordered bank.** It is not a principled generic baseline, so results depend on bank order. Use a task-agnostic generic question set, or average over random fixed subsets.

**[m] 3.7 The "error-driven" ranking needs scoping in the paper.** It ranks a hand-written bank (as the README says) rather than generating questions, and the paper should make that clear.

## 4. Baselines: fairness

**[C] 4.0 Bug: the few-shot prompt doesn't separate the demonstrations from the target, and it breaks Llama-3 completely.**
- `messages()` puts all demonstrations and the target into one user turn as an undelimited list (`Text: … Answer: A` … `Text: <target>`).
- Llama-3 reads it as "annotate all of these" and answers the *first demonstration*, which is always class A. In the original-prompt run, Llama-3 few-shot predicted "Abusive" for **200/200** ru2 items.
- Llama-3 macro-F1 with the original prompt: few-shot ru2 0.317 / ru5 0.077 / emotion 0.037. CoT was 93–100% invalid because the model spent its tokens explaining the demonstrations.
- On Llama-3, DiE's lead over few-shot (0.573 vs 0.208 mean F1) was therefore an artefact: the learned fusion was repairing a broken baseline. Qwen2 happened to be robust to the format.
- **Fix applied** (opt-in, `DIE_DEMO_FORMAT=chat`): one user/assistant turn per demonstration. Llama-3 ru2 few-shot went 0.317 → **0.799**, CoT invalid 93% → **4.5%**. Corrected results are in `results_fixed/`.

**[M] 4.0b Results are highly sensitive to the prompt wording.** The fix changes the zero-shot prompt by a *single newline* (no demonstrations are involved), yet Llama-3 zero-shot ru2 F1 moved 0.599 → 0.502. Hidden prompt variance of about ±0.1 F1 is larger than most method differences in this study. Report the mean ± sd over at least 3 paraphrased prompt templates for every method.

**[C] 4.1 CoT and self-consistency are crippled by the 96-token limit.**
- In the original run, **30% of Qwen2 generations hit the cap.** Inspection shows the model first copies the input text and then explains, so it is cut off before `Final: X`.
- Even after the prompt fix, **Qwen2 CoT is 14–56% invalid on test** (ru2 46%, ruecd 56%). Llama-3 CoT is 4.5–15% invalid; self-consistency is 0–12.5% for both. Invalid outputs count as errors (Fig 3).
- Qwen2 CoT therefore scores 0.50 mean F1, *below zero-shot* (0.547). That is a broken baseline, not evidence about reasoning.
- The few-shot demonstrations show `Answer: A` with no reasoning, while the instruction asks for `Final: LETTER`, a format mismatch that adds parse failures.
- The parser also rejects `Final: A — Abusive`.
- So "DiE beats CoT by +0.2 F1" is largely an artefact. Fixes: max_new_tokens ≥ 256, a stop on `Final:`, a tolerant parser, and demonstrations written in the CoT format. Report results both with invalid outputs counted as errors and with them excluded.

**[M] 4.2 Self-consistency ties break toward class 0.** With 3 samples and K ≥ 3, a 1-1-1 tie goes to `Abusive`, `anger` or `negative`. Use more samples, or break ties by the greedy answer.

**[M] 4.3 Letter-scoring methods are not debiased for label position.** Answer options are always presented in the same order, so "A" is always Abusive. Zero-shot, few-shot and retrieval are vulnerable to letter-position bias. Only `calibrated_few_shot` and DiE get a learned correction, which favours them. Add a contextual-calibration or option-permutation baseline.

**[m] 4.4 Few-shot uses only 2 (binary) or 1 (multi-class) demonstrations per class**, out of a demonstration partition 5–10× larger. Meanwhile DiE uses the whole seed. "Same budget" is true in labels *available* but not labels *used*. Add a k-shot sweep, or a few-shot baseline that uses all demonstrations.

**[m] 4.5 Probability mass on the letter tokens is recorded but never used.** `mass` (how much probability the model put on valid letters) is logged and ignored. Report it: low mass means the constrained decision is forced.

## 5. Statistics and reporting

**[M] 5.1 The pilot is underpowered.** On n=200, 95% CIs for ΔF1 are ±0.05–0.10 (Fig 2), so most DiE-vs-baseline contrasts are not significant after Holm correction. ru5 minority classes have 13–17 test items, so per-class F1 is unreliable.

**[M] 5.2 Multiplicity across the study is not controlled.** Holm is applied within a run only (12 comparisons), not across 5 tasks × 2 models × budgets × seeds. Pre-specify one primary contrast (for example DiE vs calibrated few-shot), and treat the rest as exploratory or correct across the family. Use B ≥ 2,000 bootstrap resamples, not 500.

**[M] 5.3 Runtime and cost comparisons are invalid as logged.** Ablations reuse the cached answers from DiE's own questions: `adaptive_unfiltered` shows 2.5 s vs DiE 124.6 s for the same 3,000 requests. The question-bank answering on discovery and fusion data (10 questions × all seed items) is charged to no method. Compare cost by token count, including those setup calls, not by wall time.

**[m] 5.4 `collect()` graphs average over every run present**, whatever budget, seed or precision. The README warns about this. The paper's figures must filter to one protocol, as `make_figures.py` does.

**[m] 5.5 4-bit quantisation was used here.** Published EACL baselines used full or half precision. Report the precision and do not mix the two.

## 6. Downstream utility experiment

**[M] 6.1 Effect sizes are small relative to noise.** In the pilot (100 gold + 300 LLM labels), the gap between the downstream seed-only model and the gold-oracle model is only 0.02–0.24 F1, and method differences are mostly within noise (Fig 4). Use a larger pool (the conference preset has 2,000), and add learning curves over pool size.

**[m] 6.2 Invalid outputs get few-shot labels before downstream training.** For CoT and self-consistency that silently mixes in few-shot labels. This is disclosed, but report the share.

**[m] 6.3 The downstream learner is only char-TF-IDF.** A fine-tuned multilingual encoder (XLM-R) is the realistic consumer of the labels. The README notes this as future work, but reviewers will expect it.

## 7. Reproduction of EACL 2026 (Maab et al.)

Not executed in this pass. It needs the cloned official repository and full RUHSOLD test sets. Issues to check first:
- the few-shot template is reconstructed from a PDF table (page 19 and clip coordinates are hard-coded);
- the published values in `PUBLISHED` should be re-verified against Table 2;
- the official runner may have used a different Llama revision.

---

## 8. Pilot results (corrected prompt, `results_fixed/`)

Settings: 4-bit NF4, seed 42, 100-label balanced human budget, k=3 questions, 200 stratified test and 300 pool texts per task.
Figures are in `results_fixed/audit_figures/`:
- Fig 1: macro-F1 heatmap.
- Fig 2: DiE minus each baseline, paired bootstrap CI and Holm–McNemar.
- Fig 3: invalid rates of generated outputs.
- Fig 4: downstream classifier.

Figures from the original-prompt run are in `results/audit_figures/`.


#### qwen2: test macro-F1

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.74  | 0.392 |     0.422 |   0.474 |   0.707 |  0.547 |
| few_shot                   | 0.814 | 0.399 |     0.577 |   0.54  |   0.834 |  0.633 |
| retrieval_few_shot         | 0.814 | 0.455 |     0.576 |   0.542 |   0.821 |  0.642 |
| calibrated_few_shot        | 0.831 | 0.371 |     0.714 |   0.6   |   0.824 |  0.668 |
| chain_of_thought           | 0.527 | 0.384 |     0.533 |   0.351 |   0.704 |  0.5   |
| self_consistency_3         | 0.745 | 0.386 |     0.573 |   0.534 |   0.832 |  0.614 |
| die_prompt                 | 0.819 | 0.407 |     0.711 |   0.597 |   0.805 |  0.668 |
| die_without_learned_fusion | 0.808 | 0.386 |     0.663 |   0.607 |   0.814 |  0.655 |
| fixed_error_questions      | 0.819 | 0.393 |     0.725 |   0.632 |   0.816 |  0.677 |
| fixed_generic_questions    | 0.815 | 0.38  |     0.7   |   0.61  |   0.831 |  0.667 |
| random_questions           | 0.805 | 0.39  |     0.675 |   0.611 |   0.755 |  0.647 |
| adaptive_unfiltered        | 0.819 | 0.429 |     0.691 |   0.597 |   0.805 |  0.668 |
| seed_char_lr               | 0.709 | 0.344 |     0.58  |   0.443 |   0.771 |  0.569 |
| full_gold_char_lr          | 0.858 | 0.677 |     0.905 |   0.699 |   0.93  |  0.814 |

#### qwen2: downstream macro-F1

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| gold_oracle                | 0.793 | 0.585 |     0.748 |   0.536 |   0.797 |  0.692 |
| die_prompt                 | 0.754 | 0.465 |     0.7   |   0.497 |   0.792 |  0.641 |
| die_without_learned_fusion | 0.756 | 0.436 |     0.695 |   0.473 |   0.814 |  0.635 |
| fixed_generic_questions    | 0.748 | 0.417 |     0.693 |   0.51  |   0.803 |  0.634 |
| retrieval_few_shot         | 0.769 | 0.456 |     0.676 |   0.423 |   0.828 |  0.63  |
| adaptive_unfiltered        | 0.754 | 0.441 |     0.677 |   0.487 |   0.792 |  0.63  |
| fixed_error_questions      | 0.754 | 0.441 |     0.679 |   0.486 |   0.781 |  0.628 |
| calibrated_few_shot        | 0.749 | 0.363 |     0.675 |   0.522 |   0.81  |  0.624 |
| chain_of_thought           | 0.756 | 0.443 |     0.64  |   0.483 |   0.783 |  0.621 |
| few_shot                   | 0.776 | 0.431 |     0.635 |   0.422 |   0.801 |  0.613 |
| self_consistency_3         | 0.743 | 0.458 |     0.595 |   0.473 |   0.751 |  0.604 |
| random_questions           | 0.727 | 0.418 |     0.66  |   0.442 |   0.758 |  0.601 |
| seed_char_lr               | 0.711 | 0.399 |     0.608 |   0.395 |   0.783 |  0.579 |
| zero_shot                  | 0.73  | 0.402 |     0.571 |   0.413 |   0.737 |  0.57  |
| seed_only                  | 0.709 | 0.344 |     0.58  |   0.443 |   0.771 |  0.569 |

#### llama3: test macro-F1

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.502 | 0.348 |     0.274 |   0.594 |   0.633 |  0.47  |
| few_shot                   | 0.799 | 0.471 |     0.605 |   0.508 |   0.787 |  0.634 |
| retrieval_few_shot         | 0.855 | 0.373 |     0.601 |   0.575 |   0.869 |  0.655 |
| calibrated_few_shot        | 0.879 | 0.468 |     0.677 |   0.579 |   0.797 |  0.68  |
| chain_of_thought           | 0.788 | 0.427 |     0.491 |   0.539 |   0.82  |  0.613 |
| self_consistency_3         | 0.794 | 0.527 |     0.534 |   0.578 |   0.796 |  0.646 |
| die_prompt                 | 0.879 | 0.423 |     0.71  |   0.605 |   0.771 |  0.678 |
| die_without_learned_fusion | 0.805 | 0.48  |     0.643 |   0.529 |   0.787 |  0.649 |
| fixed_error_questions      | 0.884 | 0.467 |     0.677 |   0.595 |   0.758 |  0.676 |
| fixed_generic_questions    | 0.884 | 0.462 |     0.681 |   0.587 |   0.766 |  0.676 |
| random_questions           | 0.854 | 0.424 |     0.725 |   0.507 |   0.755 |  0.653 |
| adaptive_unfiltered        | 0.879 | 0.424 |     0.698 |   0.604 |   0.771 |  0.675 |
| seed_char_lr               | 0.709 | 0.344 |     0.58  |   0.443 |   0.771 |  0.569 |
| full_gold_char_lr          | 0.858 | 0.677 |     0.905 |   0.699 |   0.93  |  0.814 |

#### llama3: downstream macro-F1

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| gold_oracle                | 0.793 | 0.585 |     0.748 |   0.536 |   0.797 |  0.692 |
| calibrated_few_shot        | 0.763 | 0.406 |     0.719 |   0.5   |   0.831 |  0.644 |
| fixed_error_questions      | 0.769 | 0.441 |     0.714 |   0.477 |   0.816 |  0.643 |
| adaptive_unfiltered        | 0.763 | 0.43  |     0.714 |   0.502 |   0.805 |  0.643 |
| few_shot                   | 0.726 | 0.473 |     0.709 |   0.458 |   0.822 |  0.638 |
| die_prompt                 | 0.763 | 0.426 |     0.696 |   0.496 |   0.805 |  0.637 |
| random_questions           | 0.758 | 0.457 |     0.702 |   0.456 |   0.81  |  0.637 |
| fixed_generic_questions    | 0.768 | 0.41  |     0.699 |   0.486 |   0.799 |  0.632 |
| chain_of_thought           | 0.78  | 0.501 |     0.661 |   0.429 |   0.791 |  0.632 |
| die_without_learned_fusion | 0.749 | 0.459 |     0.692 |   0.432 |   0.825 |  0.632 |
| self_consistency_3         | 0.758 | 0.504 |     0.604 |   0.391 |   0.841 |  0.62  |
| retrieval_few_shot         | 0.76  | 0.39  |     0.65  |   0.451 |   0.782 |  0.607 |
| seed_char_lr               | 0.711 | 0.399 |     0.608 |   0.395 |   0.783 |  0.579 |
| seed_only                  | 0.709 | 0.344 |     0.58  |   0.443 |   0.771 |  0.569 |
| zero_shot                  | 0.534 | 0.416 |     0.485 |   0.545 |   0.699 |  0.536 |


**Headline numbers (mean over 5 tasks):**

| | Qwen2 | Llama-3 |
|---|---|---|
| Best LLM annotation method, test F1 | 0.677 (fixed-error questions) | 0.680 (calibrated few-shot) |
| DiE-Prompt, test F1 | 0.668 | 0.678 |
| Char TF-IDF on all training gold (~7k–50k labels) | 0.814 | 0.814 |
| Downstream: 100 gold only | 0.569 | 0.569 |
| Downstream: 100 gold + 300 DiE labels | 0.641 | 0.637 |
| Downstream: 100 gold + 300 gold labels (oracle) | 0.692 | 0.692 |

How to read this:
- In downstream training, LLM labels recover about **55–60% of the benefit** that 300 extra human labels give (Qwen2: 0.072 of the 0.123 gain; Llama-3: 0.068).
- Every LLM annotator is about 0.13 F1 below a cheap supervised model trained on full human labels. That is the realistic cost/quality trade-off the paper should state.
- DiE is not distinguishable from calibrated few-shot, which needs a third of the LLM calls.

## 9. Priority fixes before the conference run

0. **Keep the multi-turn demonstration fix (4.0), and check prompt variance over at least 3 templates (4.0b).**
1. **Fix the CoT/self-consistency baselines** (4.1). Raise the token limit to at least 256, add a stop on `Final:`, use a tolerant parser and CoT-format demonstrations. This is cheap, and without it the CoT comparison won't survive review.
2. **Settle the gold-label validity of `emotion` and `toxic`** (1.1, 1.2). Add a blinded human re-annotation subset and report a human-agreement ceiling for each task.
3. **Use validation for every design choice, and pre-register** (2.3). Make k, the fusion features and the budget split validation-selected.
4. **Make "fixed error-ranked questions" and "calibrated few-shot" the main comparisons** (3.1). If adaptive selection does not beat it at the full scale, reframe the contribution as error-driven question features plus learned fusion.
5. **Report budget learning curves** (100 / 250 / 500 / 1000; the `full` preset) and the label distribution of the annotated pool (3.2, 3.4).
6. **Restrict deduplication to within each task** unless a cross-corpus experiment is added (2.1).
7. **Add a human-vs-LLM cost table** with explicit $/label and GPU-hour assumptions, and charge the setup calls (1.4, 5.3).
