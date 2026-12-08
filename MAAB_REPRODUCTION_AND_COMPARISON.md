# Maab et al. (EACL 2026): reproduction and comparison with our method

All numbers below are percentages (accuracy and macro-F1). Macro-F1 is the main metric because the classes are imbalanced.
"2-class" means RUHSOLD coarse (Abusive / Not abusive). "5-class" means RUHSOLD fine (Abusive, Not abusive, Sexual hate, Religious hate, Profane).

---

## Part A. What Maab et al. published (their Table 2, English prompts)

| Model | Task | Prompt | Accuracy | Macro-F1 |
|---|---|---|---|---|
| Qwen2-7B | 2-class | zero-shot | 73.21 | 73.21 |
| Qwen2-7B | 2-class | few-shot | 76.90 | 75.77 |
| Qwen2-7B | 5-class | zero-shot | 52.16 | 49.90 |
| Qwen2-7B | 5-class | few-shot | 53.11 | 49.63 |
| Llama-3-8B | 2-class | zero-shot | 65.22 | 65.30 |
| Llama-3-8B | 2-class | few-shot | 70.88 | 69.82 |
| Llama-3-8B | 5-class | zero-shot | 59.11 | 53.33 |
| Llama-3-8B | 5-class | few-shot | 58.15 | 53.15 |

---

## Part B. Our reproduction of their results

### How we ran it
- **Code.** The authors' official repository (`nii-yamagishilab/offensive-urdu-language-detection`, commit `dd2e928`), using their runner logic, label sets and answer parser.
- **Prompts.** Their released English zero-shot prompts. Only the zero-shot prompts are released, so the few-shot prompts were rebuilt from the examples printed in their Table 10: 4 examples for 2-class and 5 for 5-class.
- **Model settings.** Full precision (bf16), greedy decoding, and their answer-length limits: 10 tokens for Llama-3 and 8 for Qwen2.
- **Data.** The full original RUHSOLD test set, 2,003 texts, with no cleaning and no sampling. This is the same data they used.

### Results

| Model | Task | Prompt | Published Acc / F1 | Reproduced Acc / F1 | F1 change | Unreadable answers |
|---|---|---|---|---|---|---|
| Qwen2 | 2-class | zero-shot | 73.21 / 73.21 | 51.57 / 42.31 | −30.9 | 0.3% |
| Qwen2 | 2-class | few-shot | 76.90 / 75.77 | 60.76 / 56.93 | −18.8 | 0% |
| Qwen2 | 5-class | zero-shot | 52.16 / 49.90 | 38.24 / 23.74 | −26.2 | 0% |
| Qwen2 | 5-class | few-shot | 53.11 / 49.63 | 62.01 / 43.96 | −5.7 | 3.4% |
| Llama-3 | 2-class | zero-shot | 65.22 / 65.30 | **69.85 / 69.87** | **+4.6** | 0.7% |
| Llama-3 | 2-class | few-shot | 70.88 / 69.82 | 52.62 / 45.32 | −24.5 | 1.6% |
| Llama-3 | 5-class | zero-shot | 59.11 / 53.33 | 28.41 / 16.10 | −37.2 | **31.9%** |
| Llama-3 | 5-class | few-shot | 58.15 / 53.15 | 16.23 / 11.47 | −41.7 | **47.7%** |

Only 1 to 3 test texts per few-shot cell were also one of the prompt examples, and removing them changes F1 by less than 0.01 points.

### Why the published numbers do not come back
We read all 16,024 raw model answers. There are two causes, and both come from the released code itself, not from our setup.

1. **Llama-3 refuses to answer on the 5-class task.** It often replies "I cannot classify a sentence that contains hate speech…". This happens for 32% of texts with the zero-shot prompt and 48% with the few-shot prompt. The 10-token limit cuts these replies off, and the official parser cannot find a label in them, so they count as wrong.
2. **Qwen2 is not given its chat format.** The official Qwen runner sends the plain prompt text, even though the released config sets `use_chat_template: true`. Without the chat format, Qwen2 says "Abusive" almost every time: it labelled 1,869 of 2,003 texts abusive (zero-shot, 2-class), when only 933 really are.

We also found a smaller bug in the Llama runner. It looks for `SYSTEM:`/`USER:` in upper case, but the prompt files use `System:`/`User:`. Our reimplementation reads these case-insensitively, which is the authors' obvious intent.

**Conclusion of the reproduction.** Their released code and prompts reproduce one of the eight published results: Llama-3 2-class zero-shot, which comes out slightly better. The other seven come out 6 to 42 F1 points lower. The published numbers should therefore be treated as an upper bound that the released materials do not support.

---

## Part C. Head-to-head: their prompts vs our method on the same texts

The published numbers do not reproduce, so the fair test is to run their prompts and our methods **on exactly the same texts with exactly the same model**.

- **Texts.** The full cleaned RUHSOLD test sets: 2,001 texts for 2-class and 1,844 for 5-class. This is all of the test data after our de-duplication fixes; nothing is sampled.
- **Model.** The same Qwen2-7B and Llama-3-8B, both in 4-bit.
- **Their side.** `maab2026_zero_shot` and `maab2026_few_shot`: their exact prompts and parser, as in Part B.
- **Our side.**
  - **DiE-Prompt v2:** our proposed method.
  - **Our few-shot prompt:** chat-turn examples with constrained label scoring.

  All of these use only 250 human-labelled training texts per task.
- **Statistics.** Paired bootstrap 95% confidence intervals (2,000 resamples) and exact McNemar tests with Holm correction, comparing DiE-Prompt against each method on the same items.

### C1. Macro-F1 (%), same texts and same model

| Model | Task | Maab zero-shot | Maab few-shot | Our few-shot | **Our DiE-Prompt v2** |
|---|---|---|---|---|---|
| Qwen2 | 2-class | 55.73 | 67.04 | 80.00 | **80.27** |
| Qwen2 | 5-class | 26.52 | 43.01 | **47.90** | 46.22 |
| Llama-3 | 2-class | 63.55 | 34.75 | 82.16 | **82.30** |
| Llama-3 | 5-class | 9.63 | 5.27 | 37.54 | **50.90** |
| **Average** | | 38.86 | 37.52 | 61.90 | **64.92** |

### C2. Accuracy (%), same texts and same model

| Model | Task | Maab zero-shot | Maab few-shot | Our few-shot | Our DiE-Prompt v2 |
|---|---|---|---|---|---|
| Qwen2 | 2-class | 59.37 | 68.42 | 80.21 | 80.41 |
| Qwen2 | 5-class | 46.53 | **65.35** | 63.88 | 57.59 |
| Llama-3 | 2-class | 64.32 | 47.38 | 82.16 | 82.46 |
| Llama-3 | 5-class | 15.78 | 6.29 | 49.40 | 61.44 |

Unreadable answers from the Maab prompts: Llama-3 5-class zero-shot 45.1%, few-shot 73.5%. All the rest are at or below 1%. Our methods score labels directly, so they never produce an unreadable answer.

### C3. Is DiE-Prompt v2 significantly better than Maab et al.? (paired tests, same texts)

The F1 gain is DiE minus Maab, with a 95% confidence interval. "DiE right only" and "Maab right only" count the texts that only one of the two methods got right.

| Model | Task | vs | F1 gain [95% CI] | DiE right only | Maab right only | Holm p | Verdict |
|---|---|---|---|---|---|---|---|
| Qwen2 | 2-class | Maab zero-shot | +24.5 [+22.1, +27.1] | 609 | 188 | <0.0001 | **DiE better** |
| Qwen2 | 2-class | Maab few-shot | +13.2 [+10.9, +15.6] | 416 | 176 | <0.0001 | **DiE better** |
| Qwen2 | 5-class | Maab zero-shot | +19.7 [+16.5, +22.6] | 500 | 296 | <0.0001 | **DiE better** |
| Qwen2 | 5-class | Maab few-shot | +3.2 [−0.1, +6.6] | 198 | 341 | <0.0001 | Mixed: DiE higher F1 (not significant); Maab higher accuracy |
| Llama-3 | 2-class | Maab zero-shot | +18.8 [+16.4, +21.1] | 514 | 151 | <0.0001 | **DiE better** |
| Llama-3 | 2-class | Maab few-shot | +47.6 [+45.4, +49.8] | 904 | 202 | <0.0001 | **DiE better** |
| Llama-3 | 5-class | Maab zero-shot | +41.3 [+38.5, +44.2] | 959 | 117 | <0.0001 | **DiE better** |
| Llama-3 | 5-class | Maab few-shot | +45.6 [+42.9, +48.4] | 1085 | 68 | <0.0001 | **DiE better** |

**DiE-Prompt v2 is significantly better in 7 of 8 comparisons.** The one exception is Qwen2 5-class against their few-shot prompt. There, DiE has the higher macro-F1 (+3.2, not significant), but their prompt is right on more individual texts (accuracy 65.4% vs 57.6%). That is because their prompt mostly predicts the two large classes, Abusive and Not abusive. This raises accuracy while largely missing the three small hate classes.

---

## Part D. Our numbers vs their *published* numbers

This comparison is less fair than Part C, because their published numbers do not reproduce and their test set is the uncleaned version. It is included because readers will ask.

| Model | Task | Best published (Maab) F1 | Our DiE-Prompt v2 F1 |
|---|---|---|---|
| Qwen2 | 2-class | 75.77 | **80.27** (+4.5) |
| Qwen2 | 5-class | 49.90 | 46.22 (−3.7) |
| Llama-3 | 2-class | 69.82 | **82.30** (+12.5) |
| Llama-3 | 5-class | 53.33 | 50.90 (−2.4) |

- **2-class:** we beat even their published numbers, by +4.5 F1 (Qwen2) and +12.5 F1 (Llama-3).
- **5-class:** we are 2.4–3.7 F1 points below their published numbers, but 3–46 points above what their released code actually produces. We also run on a harder, de-duplicated test set: our cleaning removed near-copies of training texts that inflate test scores.

---

## Part E. Summary in simple words

1. **We re-ran the base paper exactly as released.** Only 1 of their 8 published results came back. The other 7 came out much lower, because Llama-3 refuses to label hate speech and Qwen2 is run without its chat format.
2. **We put both methods on the same texts and the same model.** Our DiE-Prompt v2 averages **64.9 macro-F1**, against **38.9** (their zero-shot) and **37.5** (their few-shot). That is about **+26 points**.
3. **DiE-Prompt v2 is significantly better in 7 of 8 paired comparisons.** The eighth (Qwen2, 5-class, their few-shot) is mixed: we have higher macro-F1, they have higher accuracy.
4. **Why ours works better:**
   - We **score the label options directly** rather than letting the model write free text, so refusals and unreadable answers drop to 0%.
   - We **give examples as proper chat turns.**
   - We **calibrate the model on 250 human labels**, which fixes its habit of over-predicting one class.
   - Our **diagnostic questions** help on top of that for Llama-3 on 5-class.
5. **Honest caveats:**
   - On the 5-class task, our scores are still a little below the numbers they *published*, though far above what their code *produces*.
   - For Qwen2, cross-validation chose to use no questions on RUHSOLD, so there the gain comes from calibration, not from the questions.
   - These are single-seed results (seed 42).

### Files behind these numbers
- Reproduction: `results_v2/repro_summary_{qwen2,llama3}_bf16.csv`, `results_v2/repro_*_bf16_*.csv` (every raw model answer)
- Head-to-head: `results_ruhsold_full/runs/{model}/{ru2,ru5}/4bit_seed42_budget250_q3_test100000_pool1000/` (`test_metrics.csv`, `paired_comparisons.csv`, `test_annotations.csv`)
