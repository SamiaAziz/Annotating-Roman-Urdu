# What we did and what improved, in simple words

**Project:** using AI language models (LLMs) to label Roman Urdu text instead of paying human annotators.
**Models used:** Qwen2-7B and Llama-3-8B, both free open models, run on our own GPU.
**Tasks:** 5 labelling jobs:
- abusive or not
- 5 types of abuse
- 7 emotions
- product review sentiment
- toxic or not

---

## 1. The goal in one sentence

Give the AI a small number of human-labelled examples (250 per task), let it label thousands of texts automatically, and check how close it gets to human labels.

---

## 2. Step 1: we checked the code and found problems

We read every file and ran the notebook on the GPU, then wrote an audit report. The main problems were:

1. **A prompt formatting mistake.** All the example texts were packed into one message, so Llama-3 got confused and its few-shot score fell to 0.21. When we gave each example its own chat turn, the score rose to 0.63.
2. **Reasoning (chain-of-thought) answers were cut off too early.** Only 96 words/tokens were allowed, so many answers never reached the final label.
3. **The answer reader was too strict.** If the model wrote `**Final: B**` instead of `Final: B`, the answer counted as wrong. About 1 in 6 good answers were thrown away this way.
4. **The datasets had serious problems.** These are covered in section 3.

---

## 3. Step 2: we fixed the datasets

| Problem we found | What it means | What we did |
|---|---|---|
| RUHSOLD 5-class validation file was an exact copy of the training file | The model would be checked on data it had already seen | Removed the copy and made a proper validation set |
| RUHSOLD 2-class and 5-class splits did not match (about 1,430 texts were "test" in one and "train" in the other) | Information could leak between tasks | Both tasks now use the same split. Mismatches went from about 1,430 to **0** |
| The toxic dataset contained about 16,000 product reviews copied from the RUECD sentiment dataset | Negative reviews were labelled "toxic", which is wrong | Removed 9,812 exact copies and 6,556 near-copies |
| 27% of emotion test texts had an almost identical copy in training (same sentence with a typo or extra dots) | Test scores looked better than they really were | Grouped near-copies so a sentence and its copy always land in the same split. The leak went from 27% to **under 1%** in every task |
| The emotion dataset's labels follow keywords too closely | A simple keyword model gets 0.90, more than human agreement would allow | Code cannot fix this. We report it honestly as a limitation |

---

## 4. Step 3: we made the experiment bigger

| | Before (pilot) | Now (extended) |
|---|---|---|
| Human labels given to the AI | 100 | **250** |
| Test texts per task | 200 | **500** |
| Texts labelled by AI for the downstream test | 300 | **1,000** |
| Statistical resamples (for confidence intervals) | 500 | **2,000** |
| Random seeds (repeat runs) | 1 | 1 finished, **2 more running now** |

Bigger numbers mean the results are more reliable and more convincing to reviewers.

---

## 5. Step 4: we improved your method (DiE-Prompt)

**Old version (v1).** For each text, the AI chose 3 yes/no "diagnostic questions" (for example, *"Does the writer express fear?"*). It then updated its answer using the replies.

**New version (v2).** We made four changes:
1. **The AI looks at each text in three ways:** no examples, a fixed set of examples, and examples that look most like that text.
2. **It answers all the diagnostic questions.** These prompts are short, so this is cheap.
3. **A small learned model combines everything** into the final label.
4. **The method chooses its own settings,** using only the 250 human labels and never the test data. It decides which views to use and whether the questions help for that task. If the questions don't help, it leaves them out.

---

## 6. Results: what improved

### Labelling quality on the test set (macro-F1, higher is better, 1.0 is perfect)

| Method | Qwen2 | Llama-3 |
|---|---|---|
| Zero-shot (no examples) | 0.559 | 0.482 |
| Few-shot (with examples) | 0.650 | 0.636 |
| Chain-of-thought (reasoning) | 0.622 | 0.640 |
| Old DiE (v1) | 0.667 | 0.695 |
| **New DiE (v2)** | **0.684** | **0.719** |

**In simple words:**
- New DiE is **better than the old DiE**: +0.017 for Qwen2 and +0.024 for Llama-3.
- New DiE is **much better than normal prompting**: +3.4 points over few-shot for Qwen2 and **+8.3 points** for Llama-3.
- New DiE is **better than reasoning prompts**, which are also slower and more expensive.
- **Biggest win, emotion labelling with Llama-3:** from **0.566 to 0.798**. For "disgust" the score rose from 0.22 to 0.67, and for "neutral" from 0.42 to 0.84.
- Llama-3: DiE was significantly better in **28 of 70** comparisons (Qwen2: 17 of 70). It was never significantly worse, except against the classifier trained on all human labels, which is only an upper reference.

### Earlier fixes that also raised scores
- Fixing the prompt format: Llama-3 few-shot went from 0.21 to 0.63.
- Fixing the reasoning length and the answer reader: unreadable answers went from up to 56% to **0%**.

### Are AI labels actually useful? (the cost-saving question)

We trained a normal classifier in three ways:

| Training data | Qwen2 | Llama-3 |
|---|---|---|
| 250 human labels only | 0.631 | 0.631 |
| 250 human + **1,000 DiE labels (free)** | **0.688** | **0.703** |
| 250 human + 1,000 more human labels (expensive) | 0.718 | 0.718 |

**In simple words:** DiE labels give **66% (Qwen2) to 84% (Llama-3)** of the benefit of paying humans to label 1,000 more texts, at almost zero cost per label. In the pilot this was only about 55–60%.

---

## 7. The honest part

- **The diagnostic questions are not the main reason for the improvement.** The gains come mostly from calibrating the prompts on the human labels. Calibrated few-shot alone already scores 0.676 (Qwen2) and 0.702 (Llama-3); DiE v2 adds +0.008 and +0.017 on top.
- **The questions do help on emotion and sentiment,** where categories are close (anger vs disgust, sad vs neutral). Before calibration, they add up to +0.08. They don't help on abuse and toxicity detection.
- **The 5-type abuse task is still hard.** The best AI method scores 0.52, while a classifier trained on all human labels scores 0.72.
- **These are results from 1 seed.** Two more seeds are running, and after them we can say whether the results are stable.

Saying this openly makes the paper stronger. Reviewers trust work that reports what did *not* work.

---

## 8. What this gives your paper (contributions)

1. **A complete framework for labelling Roman Urdu with free AI models.** It needs only 250 human labels per task and is tested on 4 datasets, 5 tasks, 2 models and 15 methods.
2. **Proof of cost saving.** AI labels give 66–84% of the value of extra human labels.
3. **Evidence of where diagnostic questions help:** emotion and sentiment, not abuse or toxicity.
4. **A practical recipe** for other low-resource languages: combine several prompt types and calibrate on a small human seed. It beats chain-of-thought and costs less.
5. **A data-quality audit of public Roman Urdu datasets.** We document copied files, mismatched splits, copied reviews in the toxic set, and near-duplicate leakage, and we release the fixes.
6. **A reliability warning:** small prompt-format changes can move scores by more than 40 points (0.21 → 0.63), so earlier published results should be read carefully.

---

## 9. What is still left

- Two more seeds (43 and 44) are running on the GPU now. After that the results will be reported as an average ± variation.
- Optional, for a stronger paper: ask 2–3 people to re-label about 300 texts to measure real human agreement.

**Main files:**
- `EXPERIMENT_REPORT_seed42.html`: full detailed report with all tables and graphs
- `AUDIT_REPORT.md`: list of problems found in the original code
- `study.py`: the updated experiment code
