# DiE-Prompt for Roman Urdu annotation — experiment report (seed 42)

This report covers one complete run: two open-weight LLMs, five Roman Urdu classification tasks, 15 annotation methods, and a downstream test. Every number is read from the run's files in `results_v2/runs/<model>/<task>/4bit_seed42_budget250_q3_test500_pool1000/`. Seeds 43 and 44 are running and will be reported separately as mean ± SD.

## 1. Research question

Can a small amount of human labelling (250 labels per task), combined with an open LLM, produce Roman Urdu labels that are close to human quality and useful for training classifiers, at lower cost? And does **Diagnostic Evidence Prompting (DiE)** improve over standard prompting?

## 2. Experimental setup

| Item | Setting |
|---|---|
| Models | Qwen2-7B-Instruct, Meta-Llama-3-8B-Instruct (ungated byte-identical mirror), 4-bit NF4 (bitsandbytes), RTX 4000 Ada 20 GB |
| Tasks | ru2 (abusive vs not), ru5 (5-class abuse), emotion (7 classes), ruecd (3-class sentiment), toxic (2 classes) |
| Human seed | 250 class-balanced gold labels per task (seed 42): 1/5 demonstrations, 2/5 discovery, 2/5 fusion |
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

| task    |   raw |   blank |   conflicts |   duplicates |   cross_exact |   cross_near |   realigned |   leak_removed |   grouped |   retained |
|:--------|------:|--------:|------------:|-------------:|--------------:|-------------:|------------:|---------------:|----------:|-----------:|
| ru2     | 10013 |       0 |           0 |           23 |             0 |            0 |           0 |             39 |        85 |       9951 |
| ru5     |  9212 |       0 |           2 |           17 |             0 |            0 |        4066 |             30 |        82 |       9163 |
| emotion | 28002 |       0 |           0 |         1026 |             0 |           25 |           0 |              0 |      8381 |      26951 |
| ruecd   | 26797 |       0 |         191 |          757 |          1304 |         1268 |           0 |              0 |       577 |      23277 |
| toxic   | 72771 |       0 |          31 |          415 |          9812 |         6556 |           0 |              0 |      3788 |      55957 |

Final split sizes:

| task    |   train |   validation |   test |
|:--------|--------:|-------------:|-------:|
| ru2     |    7151 |          799 |   2001 |
| ru5     |    6581 |          738 |   1844 |
| emotion |   21561 |         2695 |   2695 |
| ruecd   |   18621 |         2328 |   2328 |
| toxic   |   44767 |         5595 |   5595 |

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

### Qwen2-7B-Instruct

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.692 | 0.386 |     0.482 |   0.527 |   0.705 |  0.559 |
| few_shot                   | 0.794 | 0.434 |     0.605 |   0.584 |   0.833 |  0.65  |
| retrieval_few_shot         | 0.761 | 0.414 |     0.647 |   0.599 |   0.824 |  0.649 |
| calibrated_few_shot        | 0.796 | 0.456 |     0.689 |   0.627 |   0.814 |  0.676 |
| chain_of_thought           | 0.743 | 0.41  |     0.542 |   0.591 |   0.826 |  0.622 |
| self_consistency_3         | 0.758 | 0.384 |     0.579 |   0.615 |   0.816 |  0.63  |
| die_prompt                 | 0.796 | 0.444 |     0.73  |   0.627 |   0.821 |  0.684 |
| die_adaptive_eig           | 0.769 | 0.405 |     0.702 |   0.649 |   0.807 |  0.667 |
| die_without_learned_fusion | 0.777 | 0.439 |     0.688 |   0.652 |   0.835 |  0.678 |
| fixed_error_questions      | 0.769 | 0.395 |     0.744 |   0.635 |   0.807 |  0.67  |
| fixed_generic_questions    | 0.775 | 0.391 |     0.704 |   0.63  |   0.801 |  0.66  |
| random_questions           | 0.773 | 0.364 |     0.675 |   0.639 |   0.805 |  0.651 |
| adaptive_unfiltered        | 0.773 | 0.397 |     0.696 |   0.649 |   0.807 |  0.664 |
| seed_char_lr               | 0.75  | 0.467 |     0.716 |   0.488 |   0.733 |  0.631 |
| full_gold_char_lr          | 0.861 | 0.715 |     0.899 |   0.69  |   0.911 |  0.815 |

### Llama-3-8B-Instruct

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.467 | 0.409 |     0.313 |   0.596 |   0.625 |  0.482 |
| few_shot                   | 0.806 | 0.373 |     0.566 |   0.62  |   0.815 |  0.636 |
| retrieval_few_shot         | 0.804 | 0.423 |     0.652 |   0.643 |   0.803 |  0.665 |
| calibrated_few_shot        | 0.815 | 0.522 |     0.75  |   0.622 |   0.801 |  0.702 |
| chain_of_thought           | 0.806 | 0.423 |     0.536 |   0.649 |   0.784 |  0.64  |
| self_consistency_3         | 0.81  | 0.447 |     0.551 |   0.63  |   0.775 |  0.643 |
| die_prompt                 | 0.826 | 0.504 |     0.798 |   0.661 |   0.805 |  0.719 |
| die_adaptive_eig           | 0.819 | 0.457 |     0.745 |   0.674 |   0.781 |  0.695 |
| die_without_learned_fusion | 0.826 | 0.449 |     0.611 |   0.64  |   0.827 |  0.67  |
| fixed_error_questions      | 0.828 | 0.462 |     0.747 |   0.679 |   0.781 |  0.7   |
| fixed_generic_questions    | 0.826 | 0.467 |     0.734 |   0.611 |   0.776 |  0.683 |
| random_questions           | 0.818 | 0.429 |     0.673 |   0.628 |   0.796 |  0.669 |
| adaptive_unfiltered        | 0.819 | 0.463 |     0.725 |   0.674 |   0.781 |  0.692 |
| seed_char_lr               | 0.75  | 0.467 |     0.716 |   0.488 |   0.733 |  0.631 |
| full_gold_char_lr          | 0.861 | 0.715 |     0.899 |   0.69  |   0.911 |  0.815 |

![Component ladder](figures/v2_line1_component_ladder.png)

### Summary of means over the 5 tasks

| Method | Qwen2-7B-Instruct | Llama-3-8B-Instruct |
|---|---|---|
| zero_shot | 0.559 | 0.482 |
| few_shot | 0.650 | 0.636 |
| chain_of_thought | 0.622 | 0.640 |
| self_consistency_3 | 0.630 | 0.643 |
| calibrated_few_shot | 0.676 | 0.702 |
| die_adaptive_eig | 0.667 | 0.695 |
| die_prompt | 0.684 | 0.719 |
| full_gold_char_lr | 0.815 | 0.815 |

## 6. Agreement with gold labels (Cohen's κ)

### Qwen2-7B-Instruct

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.388 | 0.349 |     0.436 |   0.314 |   0.439 |  0.385 |
| few_shot                   | 0.588 | 0.401 |     0.555 |   0.404 |   0.665 |  0.523 |
| retrieval_few_shot         | 0.523 | 0.339 |     0.601 |   0.411 |   0.648 |  0.504 |
| calibrated_few_shot        | 0.593 | 0.391 |     0.64  |   0.444 |   0.629 |  0.539 |
| chain_of_thought           | 0.502 | 0.396 |     0.509 |   0.385 |   0.652 |  0.489 |
| self_consistency_3         | 0.534 | 0.368 |     0.561 |   0.419 |   0.632 |  0.503 |
| die_prompt                 | 0.593 | 0.371 |     0.687 |   0.444 |   0.644 |  0.548 |
| die_adaptive_eig           | 0.539 | 0.288 |     0.652 |   0.475 |   0.615 |  0.514 |
| die_without_learned_fusion | 0.557 | 0.4   |     0.648 |   0.485 |   0.67  |  0.552 |
| fixed_error_questions      | 0.539 | 0.276 |     0.701 |   0.454 |   0.615 |  0.517 |
| fixed_generic_questions    | 0.551 | 0.276 |     0.655 |   0.445 |   0.605 |  0.506 |
| random_questions           | 0.547 | 0.259 |     0.62  |   0.459 |   0.612 |  0.499 |
| adaptive_unfiltered        | 0.547 | 0.283 |     0.645 |   0.475 |   0.615 |  0.513 |
| seed_char_lr               | 0.503 | 0.341 |     0.676 |   0.242 |   0.479 |  0.448 |
| full_gold_char_lr          | 0.722 | 0.658 |     0.881 |   0.536 |   0.823 |  0.724 |

### Llama-3-8B-Instruct

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.116 | 0.348 |     0.232 |   0.393 |   0.325 |  0.283 |
| few_shot                   | 0.613 | 0.302 |     0.524 |   0.441 |   0.631 |  0.502 |
| retrieval_few_shot         | 0.609 | 0.391 |     0.615 |   0.483 |   0.609 |  0.541 |
| calibrated_few_shot        | 0.632 | 0.471 |     0.708 |   0.443 |   0.604 |  0.572 |
| chain_of_thought           | 0.614 | 0.308 |     0.496 |   0.478 |   0.571 |  0.493 |
| self_consistency_3         | 0.623 | 0.33  |     0.519 |   0.455 |   0.555 |  0.497 |
| die_prompt                 | 0.653 | 0.443 |     0.767 |   0.5   |   0.613 |  0.595 |
| die_adaptive_eig           | 0.64  | 0.344 |     0.703 |   0.516 |   0.569 |  0.554 |
| die_without_learned_fusion | 0.651 | 0.388 |     0.575 |   0.471 |   0.655 |  0.548 |
| fixed_error_questions      | 0.656 | 0.36  |     0.706 |   0.525 |   0.569 |  0.563 |
| fixed_generic_questions    | 0.653 | 0.36  |     0.692 |   0.42  |   0.559 |  0.537 |
| random_questions           | 0.637 | 0.33  |     0.622 |   0.446 |   0.598 |  0.527 |
| adaptive_unfiltered        | 0.64  | 0.356 |     0.68  |   0.516 |   0.569 |  0.552 |
| seed_char_lr               | 0.503 | 0.341 |     0.676 |   0.242 |   0.479 |  0.448 |
| full_gold_char_lr          | 0.722 | 0.658 |     0.881 |   0.536 |   0.823 |  0.724 |

## 7. Accuracy

### Qwen2-7B-Instruct

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.692 | 0.602 |     0.518 |   0.538 |   0.748 |  0.62  |
| few_shot                   | 0.796 | 0.618 |     0.618 |   0.602 |   0.892 |  0.705 |
| retrieval_few_shot         | 0.762 | 0.554 |     0.658 |   0.61  |   0.88  |  0.693 |
| calibrated_few_shot        | 0.798 | 0.58  |     0.692 |   0.63  |   0.868 |  0.714 |
| chain_of_thought           | 0.758 | 0.612 |     0.58  |   0.59  |   0.892 |  0.686 |
| self_consistency_3         | 0.774 | 0.6   |     0.624 |   0.612 |   0.886 |  0.699 |
| die_prompt                 | 0.798 | 0.56  |     0.732 |   0.63  |   0.872 |  0.718 |
| die_adaptive_eig           | 0.772 | 0.482 |     0.702 |   0.65  |   0.862 |  0.694 |
| die_without_learned_fusion | 0.782 | 0.618 |     0.698 |   0.656 |   0.896 |  0.73  |
| fixed_error_questions      | 0.772 | 0.48  |     0.744 |   0.636 |   0.862 |  0.699 |
| fixed_generic_questions    | 0.778 | 0.482 |     0.704 |   0.63  |   0.856 |  0.69  |
| random_questions           | 0.776 | 0.476 |     0.674 |   0.64  |   0.858 |  0.685 |
| adaptive_unfiltered        | 0.776 | 0.478 |     0.696 |   0.65  |   0.862 |  0.692 |
| seed_char_lr               | 0.75  | 0.504 |     0.722 |   0.498 |   0.786 |  0.652 |
| full_gold_char_lr          | 0.862 | 0.778 |     0.898 |   0.69  |   0.94  |  0.834 |

### Llama-3-8B-Instruct

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.584 | 0.582 |     0.344 |   0.594 |   0.652 |  0.551 |
| few_shot                   | 0.806 | 0.496 |     0.592 |   0.626 |   0.866 |  0.677 |
| retrieval_few_shot         | 0.804 | 0.578 |     0.67  |   0.656 |   0.852 |  0.712 |
| calibrated_few_shot        | 0.818 | 0.636 |     0.75  |   0.63  |   0.852 |  0.737 |
| chain_of_thought           | 0.806 | 0.486 |     0.568 |   0.652 |   0.844 |  0.671 |
| self_consistency_3         | 0.81  | 0.498 |     0.588 |   0.636 |   0.83  |  0.672 |
| die_prompt                 | 0.828 | 0.612 |     0.8   |   0.668 |   0.856 |  0.753 |
| die_adaptive_eig           | 0.822 | 0.52  |     0.746 |   0.678 |   0.83  |  0.719 |
| die_without_learned_fusion | 0.826 | 0.572 |     0.636 |   0.646 |   0.88  |  0.712 |
| fixed_error_questions      | 0.83  | 0.528 |     0.748 |   0.684 |   0.83  |  0.724 |
| fixed_generic_questions    | 0.828 | 0.53  |     0.736 |   0.614 |   0.826 |  0.707 |
| random_questions           | 0.82  | 0.5   |     0.676 |   0.632 |   0.844 |  0.694 |
| adaptive_unfiltered        | 0.822 | 0.538 |     0.726 |   0.678 |   0.83  |  0.719 |
| seed_char_lr               | 0.75  | 0.504 |     0.722 |   0.498 |   0.786 |  0.652 |
| full_gold_char_lr          | 0.862 | 0.778 |     0.898 |   0.69  |   0.94  |  0.834 |

## 8. Statistical comparisons: DiE v2 minus each reference

Each cell gives ΔF1, the paired bootstrap 95% CI, and the Holm-adjusted McNemar p. ** marks p < 0.05.

### Qwen2-7B-Instruct

| reference             | ru2                               | ru5                               | emotion                           | ruecd                             | toxic                             |
|:----------------------|:----------------------------------|:----------------------------------|:----------------------------------|:----------------------------------|:----------------------------------|
| zero_shot             | +0.104 [+0.067,+0.145] p=0.000 ** | +0.058 [+0.001,+0.116] p=0.323    | +0.247 [+0.200,+0.295] p=0.000 ** | +0.099 [+0.052,+0.149] p=0.008 ** | +0.116 [+0.079,+0.153] p=0.000 ** |
| few_shot              | +0.003 [-0.008,+0.015] p=1.000    | +0.009 [-0.034,+0.055] p=0.034 ** | +0.124 [+0.078,+0.172] p=0.000 ** | +0.043 [+0.009,+0.074] p=1.000    | -0.011 [-0.043,+0.022] p=1.000    |
| retrieval_few_shot    | +0.035 [+0.007,+0.063] p=0.267    | +0.030 [-0.015,+0.075] p=0.845    | +0.083 [+0.038,+0.130] p=0.018 ** | +0.028 [-0.009,+0.066] p=1.000    | -0.003 [-0.031,+0.025] p=1.000    |
| chain_of_thought      | +0.053 [+0.019,+0.092] p=0.413    | +0.034 [-0.023,+0.088] p=0.175    | +0.187 [+0.140,+0.232] p=0.000 ** | +0.036 [-0.010,+0.081] p=1.000    | -0.004 [-0.045,+0.035] p=1.000    |
| self_consistency_3    | +0.038 [+0.005,+0.077] p=0.946    | +0.059 [+0.006,+0.113] p=0.323    | +0.150 [+0.107,+0.193] p=0.000 ** | +0.012 [-0.027,+0.057] p=1.000    | +0.006 [-0.035,+0.048] p=1.000    |
| calibrated_few_shot   | +0.000 [+0.000,+0.000] p=1.000    | -0.012 [-0.047,+0.023] p=0.506    | +0.040 [+0.001,+0.082] p=0.451    | +0.000 [+0.000,+0.000] p=1.000    | +0.008 [-0.014,+0.030] p=1.000    |
| die_adaptive_eig      | +0.027 [+0.003,+0.055] p=0.594    | +0.039 [-0.007,+0.085] p=0.007 ** | +0.027 [-0.009,+0.064] p=0.567    | -0.022 [-0.052,+0.009] p=1.000    | +0.015 [-0.005,+0.036] p=1.000    |
| fixed_error_questions | +0.027 [+0.003,+0.055] p=0.594    | +0.048 [+0.002,+0.097] p=0.002 ** | -0.014 [-0.049,+0.022] p=1.000    | -0.009 [-0.037,+0.021] p=1.000    | +0.015 [-0.005,+0.036] p=1.000    |
| seed_char_lr          | +0.046 [-0.001,+0.093] p=0.566    | -0.023 [-0.079,+0.036] p=0.323    | +0.013 [-0.031,+0.059] p=1.000    | +0.139 [+0.082,+0.194] p=0.000 ** | +0.089 [+0.041,+0.137] p=0.001 ** |

Significant at Holm p < 0.05: DiE better in 17 of 70 comparisons, worse in 4 (the worse ones are all the full-gold TF-IDF upper reference).

### Llama-3-8B-Instruct

| reference             | ru2                               | ru5                               | emotion                           | ruecd                             | toxic                             |
|:----------------------|:----------------------------------|:----------------------------------|:----------------------------------|:----------------------------------|:----------------------------------|
| zero_shot             | +0.359 [+0.308,+0.407] p=0.000 ** | +0.095 [+0.033,+0.157] p=0.638    | +0.486 [+0.439,+0.532] p=0.000 ** | +0.065 [+0.022,+0.109] p=0.016 ** | +0.180 [+0.137,+0.219] p=0.000 ** |
| few_shot              | +0.020 [-0.013,+0.052] p=1.000    | +0.131 [+0.072,+0.195] p=0.000 ** | +0.233 [+0.189,+0.279] p=0.000 ** | +0.040 [-0.000,+0.082] p=0.553    | -0.010 [-0.038,+0.016] p=1.000    |
| retrieval_few_shot    | +0.022 [-0.011,+0.053] p=1.000    | +0.081 [+0.021,+0.141] p=0.638    | +0.146 [+0.106,+0.185] p=0.000 ** | +0.018 [-0.017,+0.054] p=1.000    | +0.002 [-0.023,+0.027] p=1.000    |
| chain_of_thought      | +0.020 [-0.016,+0.056] p=1.000    | +0.082 [+0.030,+0.132] p=0.000 ** | +0.262 [+0.215,+0.306] p=0.000 ** | +0.012 [-0.031,+0.056] p=1.000    | +0.021 [-0.016,+0.056] p=1.000    |
| self_consistency_3    | +0.016 [-0.020,+0.054] p=1.000    | +0.057 [+0.008,+0.108] p=0.000 ** | +0.247 [+0.203,+0.291] p=0.000 ** | +0.031 [-0.012,+0.074] p=1.000    | +0.030 [-0.007,+0.065] p=0.816    |
| calibrated_few_shot   | +0.011 [-0.024,+0.043] p=1.000    | -0.018 [-0.060,+0.025] p=0.638    | +0.048 [+0.016,+0.084] p=0.009 ** | +0.039 [+0.003,+0.075] p=0.553    | +0.004 [-0.026,+0.033] p=1.000    |
| die_adaptive_eig      | +0.006 [-0.028,+0.038] p=1.000    | +0.048 [-0.003,+0.096] p=0.002 ** | +0.054 [+0.018,+0.091] p=0.009 ** | -0.013 [-0.044,+0.018] p=1.000    | +0.024 [+0.000,+0.047] p=0.241    |
| fixed_error_questions | -0.002 [-0.035,+0.031] p=1.000    | +0.042 [-0.001,+0.089] p=0.003 ** | +0.051 [+0.019,+0.085] p=0.008 ** | -0.019 [-0.048,+0.010] p=1.000    | +0.024 [+0.000,+0.047] p=0.241    |
| seed_char_lr          | +0.076 [+0.027,+0.122] p=0.021 ** | +0.037 [-0.020,+0.094] p=0.001 ** | +0.082 [+0.036,+0.127] p=0.005 ** | +0.173 [+0.118,+0.226] p=0.000 ** | +0.072 [+0.019,+0.124] p=0.031 ** |

Significant at Holm p < 0.05: DiE better in 28 of 70 comparisons, worse in 3 (the worse ones are all the full-gold TF-IDF upper reference).

## 9. Which evidence DiE v2 selected (5-fold CV on the 250-label seed)

| Model | Task | Selected features | C |
|---|---|---|---|
| Qwen2-7B-Instruct | ru2 | few+none | 1.0 |
| Qwen2-7B-Instruct | ru5 | multi+none | 0.3 |
| Qwen2-7B-Instruct | emotion | few+err6 | 0.1 |
| Qwen2-7B-Instruct | ruecd | few+none | 1.0 |
| Qwen2-7B-Instruct | toxic | multi+none | 0.1 |
| Llama-3-8B-Instruct | ru2 | multi+all | 1.0 |
| Llama-3-8B-Instruct | ru5 | multi+err6 | 0.03 |
| Llama-3-8B-Instruct | emotion | multi+err3 | 1.0 |
| Llama-3-8B-Instruct | ruecd | multi+err3 | 0.3 |
| Llama-3-8B-Instruct | toxic | multi+err3 | 0.3 |

`few` means few-shot scores; `ens` means zero-shot + few-shot + retrieval scores. `none`, `err3`, `err6` and `all` give the number of error-ranked diagnostic questions used.

Top-ranked diagnostic questions by confusion-weighted separability, learned from the discovery partition:

| Model | Task | Rank 1 | Rank 2 | Rank 3 |
|---|---|---|---|---|
| Qwen2-7B-Instruct | ru2 | Does the message express contempt toward a person or group? (0.42) | Is profanity used without a clear target? (0.38) | Does the writer directly insult a person or group? (0.35) |
| Qwen2-7B-Instruct | ru5 | Is profanity used without a clear target? (0.30) | Does the message express contempt toward a person or group? (0.29) | Is a negative judgment directed at a religious identity or belief? (0.25) |
| Qwen2-7B-Instruct | emotion | Does the writer express fear or worry about a possible threat? (0.37) | Does the writer blame someone or express hostility? (0.34) | Does the writer express shock rather than anticipation of harm? (0.32) |
| Qwen2-7B-Instruct | ruecd | Does the writer express an overall unfavorable evaluation? (0.39) | Does the writer express an overall favorable evaluation? (0.31) | Does the text contain both praise and criticism? (0.25) |
| Qwen2-7B-Instruct | toxic | Is profanity used without a clear target? (0.55) | Does the message express contempt toward a person or group? (0.38) | Is there explicit vulgar or obscene language? (0.35) |
| Llama-3-8B-Instruct | ru2 | Does the writer directly insult a person or group? (0.47) | Does the writer threaten harm or wish harm on someone? (0.45) | Is hostility or degradation based on gender or sex? (0.39) |
| Llama-3-8B-Instruct | ru5 | Does the writer threaten harm or wish harm on someone? (0.22) | Is the expression an ordinary friendly joke without apparent hostility? (0.20) | Does the writer directly insult a person or group? (0.17) |
| Llama-3-8B-Instruct | emotion | Does the writer express fear or worry about a possible threat? (0.26) | Does the writer express anger or irritation? (0.24) | Does the writer blame someone or express hostility? (0.23) |
| Llama-3-8B-Instruct | ruecd | Does the writer express an overall unfavorable evaluation? (0.20) | Does the writer express an overall favorable evaluation? (0.19) | Does the text contain both praise and criticism? (0.18) |
| Llama-3-8B-Instruct | toxic | Does the writer directly insult a person or group? (0.47) | Is there explicit vulgar or obscene language? (0.42) | Does the writer threaten harm or wish harm on someone? (0.36) |

## 10. Effect of each diagnostic question (Bayesian update, no fusion)

This shows the test macro-F1 of the few-shot posterior after 0, 1, 2 and 3 adaptively chosen questions (DiE v1 evidence).

|                            |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| ('Llama-3-8B-Instruct', 0) | 0.806 | 0.373 |     0.566 |   0.62  |   0.815 |  0.636 |
| ('Llama-3-8B-Instruct', 1) | 0.826 | 0.369 |     0.601 |   0.628 |   0.83  |  0.651 |
| ('Llama-3-8B-Instruct', 2) | 0.806 | 0.408 |     0.614 |   0.634 |   0.84  |  0.661 |
| ('Llama-3-8B-Instruct', 3) | 0.826 | 0.449 |     0.611 |   0.64  |   0.827 |  0.67  |
| ('Qwen2-7B-Instruct', 0)   | 0.794 | 0.434 |     0.605 |   0.584 |   0.833 |  0.65  |
| ('Qwen2-7B-Instruct', 1)   | 0.787 | 0.435 |     0.643 |   0.612 |   0.837 |  0.663 |
| ('Qwen2-7B-Instruct', 2)   | 0.775 | 0.451 |     0.678 |   0.641 |   0.836 |  0.676 |
| ('Qwen2-7B-Instruct', 3)   | 0.777 | 0.439 |     0.688 |   0.652 |   0.835 |  0.678 |

![F1 vs questions](figures/v2_line2_f1_vs_questions.png)

## 11. Per-class F1 on emotion (the task where questions matter most)

### Qwen2-7B-Instruct

| label    |   few_shot |   calibrated_few_shot |   die_prompt |
|:---------|-----------:|----------------------:|-------------:|
| anger    |      0.432 |                 0.593 |        0.839 |
| disgust  |      0.342 |                 0.454 |        0.566 |
| fear     |      0.612 |                 0.69  |        0.723 |
| happy    |      0.67  |                 0.763 |        0.75  |
| neutral  |      0.803 |                 0.81  |        0.786 |
| sad      |      0.638 |                 0.748 |        0.676 |
| surprise |      0.74  |                 0.765 |        0.767 |

### Llama-3-8B-Instruct

| label    |   few_shot |   calibrated_few_shot |   die_prompt |
|:---------|-----------:|----------------------:|-------------:|
| anger    |      0.757 |                 0.848 |        0.886 |
| disgust  |      0.217 |                 0.52  |        0.671 |
| fear     |      0.596 |                 0.821 |        0.812 |
| happy    |      0.779 |                 0.814 |        0.833 |
| neutral  |      0.423 |                 0.797 |        0.844 |
| sad      |      0.679 |                 0.725 |        0.785 |
| surprise |      0.508 |                 0.723 |        0.756 |

## 12. Annotation pool quality (1,000 texts per task, scored against hidden gold)

### Qwen2-7B-Instruct

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.71  | 0.399 |     0.453 |   0.499 |   0.728 |  0.558 |
| few_shot                   | 0.771 | 0.435 |     0.572 |   0.57  |   0.85  |  0.64  |
| retrieval_few_shot         | 0.783 | 0.436 |     0.577 |   0.603 |   0.817 |  0.643 |
| calibrated_few_shot        | 0.776 | 0.451 |     0.658 |   0.624 |   0.84  |  0.67  |
| die_prompt                 | 0.776 | 0.453 |     0.718 |   0.624 |   0.832 |  0.681 |
| die_adaptive_eig           | 0.75  | 0.392 |     0.647 |   0.631 |   0.836 |  0.651 |
| die_without_learned_fusion | 0.769 | 0.447 |     0.68  |   0.61  |   0.845 |  0.67  |
| fixed_error_questions      | 0.75  | 0.409 |     0.661 |   0.618 |   0.836 |  0.655 |
| fixed_generic_questions    | 0.755 | 0.391 |     0.64  |   0.615 |   0.837 |  0.648 |
| random_questions           | 0.765 | 0.406 |     0.603 |   0.605 |   0.828 |  0.642 |
| adaptive_unfiltered        | 0.759 | 0.391 |     0.651 |   0.631 |   0.836 |  0.653 |
| seed_char_lr               | 0.731 | 0.456 |     0.707 |   0.476 |   0.764 |  0.627 |

### Llama-3-8B-Instruct

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.493 | 0.406 |     0.284 |   0.573 |   0.613 |  0.474 |
| few_shot                   | 0.813 | 0.396 |     0.524 |   0.56  |   0.815 |  0.622 |
| retrieval_few_shot         | 0.8   | 0.43  |     0.621 |   0.604 |   0.816 |  0.654 |
| calibrated_few_shot        | 0.827 | 0.507 |     0.696 |   0.566 |   0.808 |  0.681 |
| die_prompt                 | 0.808 | 0.477 |     0.735 |   0.646 |   0.829 |  0.699 |
| die_adaptive_eig           | 0.831 | 0.44  |     0.683 |   0.623 |   0.787 |  0.673 |
| die_without_learned_fusion | 0.82  | 0.416 |     0.569 |   0.583 |   0.83  |  0.644 |
| fixed_error_questions      | 0.829 | 0.449 |     0.678 |   0.632 |   0.787 |  0.675 |
| fixed_generic_questions    | 0.831 | 0.452 |     0.689 |   0.586 |   0.791 |  0.67  |
| random_questions           | 0.825 | 0.436 |     0.662 |   0.574 |   0.804 |  0.66  |
| adaptive_unfiltered        | 0.831 | 0.439 |     0.684 |   0.623 |   0.787 |  0.673 |
| seed_char_lr               | 0.731 | 0.456 |     0.707 |   0.476 |   0.764 |  0.627 |

## 13. Downstream utility: classifier trained on 250 gold + 1,000 method-labelled texts

### Qwen2-7B-Instruct

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| seed_only                  | 0.75  | 0.467 |     0.716 |   0.488 |   0.733 |  0.631 |
| zero_shot                  | 0.788 | 0.503 |     0.728 |   0.503 |   0.73  |  0.65  |
| few_shot                   | 0.775 | 0.51  |     0.763 |   0.531 |   0.779 |  0.671 |
| retrieval_few_shot         | 0.796 | 0.46  |     0.756 |   0.57  |   0.786 |  0.673 |
| calibrated_few_shot        | 0.783 | 0.512 |     0.77  |   0.551 |   0.785 |  0.68  |
| die_prompt                 | 0.783 | 0.512 |     0.796 |   0.551 |   0.799 |  0.688 |
| die_adaptive_eig           | 0.749 | 0.461 |     0.764 |   0.57  |   0.786 |  0.666 |
| die_without_learned_fusion | 0.779 | 0.505 |     0.767 |   0.592 |   0.795 |  0.688 |
| fixed_error_questions      | 0.749 | 0.427 |     0.759 |   0.573 |   0.786 |  0.659 |
| fixed_generic_questions    | 0.755 | 0.438 |     0.763 |   0.548 |   0.782 |  0.657 |
| random_questions           | 0.771 | 0.48  |     0.764 |   0.549 |   0.78  |  0.669 |
| adaptive_unfiltered        | 0.747 | 0.449 |     0.764 |   0.57  |   0.786 |  0.663 |
| seed_char_lr               | 0.75  | 0.493 |     0.717 |   0.514 |   0.695 |  0.634 |
| gold_oracle                | 0.81  | 0.626 |     0.811 |   0.526 |   0.815 |  0.718 |

### Llama-3-8B-Instruct

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| seed_only                  | 0.75  | 0.467 |     0.716 |   0.488 |   0.733 |  0.631 |
| zero_shot                  | 0.625 | 0.525 |     0.62  |   0.558 |   0.694 |  0.605 |
| few_shot                   | 0.78  | 0.507 |     0.722 |   0.528 |   0.83  |  0.673 |
| retrieval_few_shot         | 0.78  | 0.512 |     0.763 |   0.548 |   0.812 |  0.683 |
| calibrated_few_shot        | 0.799 | 0.542 |     0.777 |   0.564 |   0.818 |  0.7   |
| die_prompt                 | 0.819 | 0.532 |     0.78  |   0.563 |   0.822 |  0.703 |
| die_adaptive_eig           | 0.801 | 0.483 |     0.786 |   0.576 |   0.799 |  0.689 |
| die_without_learned_fusion | 0.78  | 0.515 |     0.738 |   0.547 |   0.826 |  0.681 |
| fixed_error_questions      | 0.801 | 0.488 |     0.794 |   0.592 |   0.799 |  0.695 |
| fixed_generic_questions    | 0.805 | 0.478 |     0.785 |   0.575 |   0.799 |  0.689 |
| random_questions           | 0.801 | 0.508 |     0.779 |   0.557 |   0.82  |  0.693 |
| adaptive_unfiltered        | 0.801 | 0.461 |     0.781 |   0.576 |   0.799 |  0.683 |
| seed_char_lr               | 0.75  | 0.493 |     0.717 |   0.514 |   0.695 |  0.634 |
| gold_oracle                | 0.81  | 0.626 |     0.811 |   0.526 |   0.815 |  0.718 |

| Model | 250 gold only | + 1,000 few-shot | + 1,000 DiE v2 | + 1,000 gold (oracle) | Share of oracle gain recovered by DiE |
|---|---|---|---|---|---|
| Qwen2-7B-Instruct | 0.631 | 0.671 | 0.688 | 0.718 | 66% |
| Llama-3-8B-Instruct | 0.631 | 0.673 | 0.703 | 0.718 | 84% |

![Downstream](figures/v2_line3_downstream.png)

## 14. Compute cost (as logged; cached calls are cheaper)

| model   |   hours |   input_mtok |   output_mtok |
|:--------|--------:|-------------:|--------------:|
| llama3  |    3.29 |        28.74 |          0.63 |
| qwen2   |    1.44 |        28.55 |          0.6  |

Minutes by stage:

| kind             |   llama3 |   qwen2 |
|:-----------------|---------:|--------:|
| cot              |     24.7 |     7   |
| few              |     25.7 |    11   |
| questions        |     47.3 |    24.3 |
| retrieval        |     31.9 |    13.3 |
| self_consistency |     60.8 |    27   |
| zero             |      7.1 |     3.6 |

Qwen2 times are understated because ru2/ru5 calls were already cached from an interrupted first attempt; Llama-3 (about 3.3 GPU-hours for 5 tasks) is the representative cost. Diagnostic questions cost about as much as few-shot scoring, and self-consistency is the most expensive method.

## 15. Pilot (v1) vs extended (v2)

![Pilot vs extended](figures/v2_line4_pilot_vs_extended.png)

The pilot used 100 labels, 200 test texts, the original splits and a 96-token CoT, so the two runs are not strictly comparable.

## 16. Findings (seed 42)

1. **DiE v2 is the strongest LLM-only pipeline on average.**
   - Mean macro-F1: 0.684 (Qwen2) and 0.719 (Llama-3).
   - Over few-shot: +0.034 and +0.083.
   - Over CoT: +0.061 and +0.079.
   - Over the earlier adaptive DiE v1: +0.017 and +0.024.
2. **Calibration does most of the work; extra views and questions add a smaller gain on top.**
   - Calibrated few-shot alone reaches 0.676 / 0.702, so DiE v2 adds +0.007 / +0.017 over it.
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
LLAMA3_SOURCE_REPO=NousResearch/Meta-Llama-3-8B-Instruct python study.py --stage experiment --preset extended \
  --seeds 42 --precision 4bit --batch 16 --models qwen2 llama3 --out results_v2
python v2_figures.py results_v2 results_fixed
python make_seed42_report.py
```
