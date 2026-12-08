# Low-Cost Annotation of Roman Urdu with Open-Weight Large Language Models: Diagnostic Evidence Prompting and Calibrated Multi-View Fusion

---

## 3. Methodology

### 3.1 Problem formulation

We study LLM-assisted annotation of Roman Urdu text under a strict human-labelling budget. For each task with label set 𝒴 = {1, …, K}, an annotator has access to:

- an unlabelled corpus 𝒰;
- a small human-labelled seed set 𝒮 (|𝒮| = 250 per task in our main setting);
- a frozen open-weight LLM that may be prompted but not fine-tuned.

The goal is a labelling function f: x ↦ ŷ ∈ 𝒴 that agrees with human gold labels as closely as possible. We evaluate it in two ways:

- **Intrinsic quality:** agreement with gold labels on a held-out test set.
- **Extrinsic utility:** the quality of a supervised classifier trained on the labels f produces.

Human cost is the size of 𝒮. LLM cost is GPU time and the number of tokens processed.

### 3.2 Datasets

#### 3.2.1 Selection criteria

We selected corpora that meet four criteria:

1. They are written in **Roman Urdu**, the Latin-script form of Urdu widely used on social media and e-commerce platforms, and are **publicly available** with human-assigned labels.
2. They cover **different annotation constructs**: offensive language, its fine-grained subtypes, emotion, sentiment and toxicity. Together these span both subjective and lexically grounded labelling decisions.
3. They differ in **label granularity**, from 2 to 7 classes, so that we can study how annotation difficulty grows with the number of classes.
4. They differ in **class balance**, from roughly uniform to strongly skewed, matching realistic annotation conditions.

Four corpora satisfying these criteria yield five classification tasks.

- **RUHSOLD (Roman Urdu Hate Speech and Offensive Language Dataset).** RUHSOLD is the standard benchmark for Roman Urdu offensive-language detection and comes with official train/validation/test partitions. It provides two label sets over the same tweets: a coarse task (**ru2**: Abusive vs Not abusive) and a fine-grained task (**ru5**: Abusive, Not abusive, Religious hate, Sexual hate, Profane). Using both lets us measure how LLM annotation quality degrades when a binary decision is split into overlapping subcategories.
- **RUEmoCorp.** We use the human-annotated CSV release (28,002 messages, 7 emotion classes: anger, disgust, fear, happy, neutral, sad, surprise). The machine-labelled silver subset is excluded. Emotion is our most semantically fine-grained task, where neighbouring categories (anger/disgust, sad/neutral) are easily confused.
- **RUECD (Roman Urdu E-Commerce Dataset).** Product reviews labelled negative, positive or neutral (**ruecd**). It represents opinion annotation in a commercial domain, which is a common real-world use of low-cost labelling.
- **Roman Urdu Toxic Corpus.** A large binary corpus (normal vs toxic; 72,771 rows) used for the **toxic** task. It is the largest of the four and the most imbalanced.

#### 3.2.2 Dataset attributes

**Table 1.** Datasets and tasks after cleaning (Section 3.3). Lengths are in whitespace tokens. Splits for RUEmoCorp, RUECD and the toxic corpus were constructed by us, because no aligned official split is distributed with these files.

| Task | Corpus | Domain | Classes | Raw rows | Retained rows | Train / Val / Test | Mean (median) length | Class distribution | Split origin |
|---|---|---|---|---|---|---|---|---|---|
| ru2 | RUHSOLD | Twitter | 2: Abusive, Not abusive | 10,013 | 9,951 | 7,151 / 799 / 2,001 | 17.1 (13) | 46.5% / 53.5% | Official |
| ru5 | RUHSOLD | Twitter | 5: Abusive, Not abusive, Religious hate, Sexual hate, Profane | 9,212 | 9,163 | 6,581 / 738 / 1,844 | 17.1 (13) | 24.0 / 53.5 / 7.8 / 8.3 / 6.3% | Aligned to ru2 |
| emotion | RUEmoCorp | Social media | 7: anger, disgust, fear, happy, neutral, sad, surprise | 28,002 | 26,951 | 21,561 / 2,695 / 2,695 | 19.0 (14) | 13.7–14.8% each | Grouped stratified 80/10/10 |
| ruecd | RUECD | E-commerce reviews | 3: negative, neutral, positive | 26,797 | 23,277 | 18,621 / 2,328 / 2,328 | 14.1 (10) | 31.5 / 32.1 / 36.4% | Grouped stratified 80/10/10 |
| toxic | Roman Urdu Toxic Corpus | Mixed web text | 2: normal, toxic | 72,771 | 55,957 | 44,767 / 5,595 / 5,595 | 21.5 (16) | 79.4% / 20.6% | Grouped stratified 80/10/10 |

### 3.3 Data normalisation, cleaning and leakage control

#### 3.3.1 Text normalisation

All texts receive the same minimal normalisation:

- Unicode NFKC normalisation.
- URLs replaced with `[URL]` and user mentions with `[USER]`.
- Control characters removed and whitespace collapsed.

We deliberately keep casing, punctuation, emoji, code-switched English and non-standard spellings. These are characteristic of Roman Urdu and carry emotional and pragmatic signal. A case-folded copy of each normalised text is used only as a deduplication key.

#### 3.3.2 Deduplication and label conflicts

- **Exact duplicates within a task** are collapsed. When copies occur in several official splits, the test copy is kept first, then validation, then train.
- **Label conflicts:** groups of identical texts that carry different gold labels are removed, because no single gold label can be assigned. This removed 191 RUECD and 31 toxic-corpus items.
- **Cross-corpus overlap:** corpora are processed in a fixed order, and any text already present in an earlier, distinct corpus is removed from the later one.

#### 3.3.3 Problems identified in the public releases

Before running any model we audited the raw releases and found four problems that affect validity.

1. **Duplicated partition in RUHSOLD-ru5.** The released fine-grained validation file is byte-identical to the fine-grained training file.
2. **Misaligned RUHSOLD partitions.** Every ru5 text also appears in ru2, but the two releases assign them to different splits. About 1,430 texts are test items in one task and training items in the other. We therefore assign each ru5 text the official ru2 split, which moved 4,066 ru5 texts and left zero misaligned items.
3. **Product reviews inside the toxic corpus.** 9,812 toxic-corpus texts are exact copies of RUECD reviews, and a further 6,556 are near-copies. On the shared texts, the reviews labelled "toxic" were overwhelmingly negative reviews (733 negative vs 81 neutral and 20 positive), which mixes sentiment into the toxicity construct. All of these items were removed from the toxic task.
4. **Near-duplicate leakage.** Many corpora contain the same message with small edits: a typo, repeated punctuation, or an added word. Before correction, 26.8% of RUEmoCorp test items had a near-copy in the training split, with 99% label agreement.

#### 3.3.4 Near-duplicate grouping

To control near-duplicate leakage we:

1. Represent each text with character 3–5-gram TF-IDF vectors (word-boundary aware, sub-linear term frequency).
2. Link two texts whose cosine similarity is at least 0.8, and treat each connected component as one near-duplicate group.
3. Assign groups, not individual texts, to splits:
   - For corpora without an aligned official split, we use a stratified group 10-fold assignment: one fold for test, one for validation, eight for training.
   - For official splits, each group is kept in its highest-priority split, and lower-priority copies are removed.

The same 0.8 threshold is used to remove near-copies of earlier corpora (item 3 above). We also exclude from the annotation pool any text in the same group as a human seed item.

After this procedure, at most 0.9% of test items in any task have a training near-copy at cosine ≥ 0.8.

### 3.4 Experimental protocol

#### 3.4.1 Human seed and its partitions

For each task we draw a **class-balanced human seed** of 250 training items (sampling seed 42). Within each class, the seed is split into three disjoint parts:

| Partition | Share | Purpose |
|---|---|---|
| Demonstrations | 1/5 | Source of in-context examples |
| Discovery | 2/5 | Estimating how diagnostic answers relate to classes, and ranking questions |
| Fusion | 2/5 | Training the calibration and fusion models (together with discovery in DiE v2; Section 3.6.3) |

For a binary task this gives 25 demonstration, 50 discovery and 50 fusion items per class. For the seven-class emotion task it gives 7, 14 and 14–15 per class. Every method receives the same 250 human labels; no method sees any other gold label.

#### 3.4.2 Evaluation and annotation sets

- **Test set:** 500 held-out test items per task, drawn by stratified sampling and identical for all methods.
- **Annotation pool:** 1,000 unlabelled training items per task, disjoint from the seed and its near-duplicate groups. Every LLM method labels this pool, and the pool labels feed the downstream study (Section 3.8).

#### 3.4.3 Models and inference

We use two open-weight instruction-tuned models, **Qwen2-7B-Instruct** and **Meta-Llama-3-8B-Instruct**, in 4-bit NF4 quantisation on a single 20 GB GPU. Each model's official chat template is applied.

**Constrained label scoring.** Except for the generative baselines, labels are not produced by free generation. The prompt lists the label options as capital letters A, B, C… with a one-line definition for each. We read the model's next-token logits for those letters and renormalise them into a distribution p(y | x). This has three benefits:

- every output is a valid label;
- the model supplies a full probability vector, which later stages use;
- one forward pass per text suffices.

All prompts state that the quoted text is data and not instructions, which guards against prompt injection from the corpus.

### 3.5 Annotation methods (baselines)

1. **Zero-shot:** task instruction, label options with definitions, and the target text.
2. **Few-shot:** as zero-shot, plus in-context demonstrations from the demonstration partition: one per class, or two per class for binary tasks.
   - Each demonstration is presented as its own user turn (options + text) followed by an assistant turn containing the gold letter. The final user turn holds the target text.
   - We adopted this multi-turn format after observing that placing all demonstrations in one user message severely degraded Llama-3 (Section 4.6).
3. **Retrieval few-shot:** the same format, but the demonstrations for each target are the most similar items (character TF-IDF cosine) within each class of the demonstration partition.
4. **Calibrated few-shot:** a multinomial logistic regression trained on the few-shot log-probabilities of the seed items. It corrects label bias and miscalibration in the raw LLM scores.
5. **Chain-of-thought (CoT):** the few-shot prompt with an instruction to briefly explain the evidence and end with `Final: <letter>`. Decoding is greedy with up to 256 new tokens. The final letter is extracted with a format-tolerant parser, and unparseable outputs count as errors.
6. **Self-consistency (SC-3):** three CoT samples (temperature 0.7, top-p 0.9), combined by majority vote.
7. **Seed TF-IDF/LR:** a character 2–5-gram TF-IDF logistic-regression classifier trained on the 250 seed labels only, with no LLM.
8. **Full-gold TF-IDF/LR:** the same classifier trained on the entire gold training split. This is an upper reference representing a fully human-annotated corpus, not a low-budget competitor.

For all logistic-regression calibrators, the inverse regularisation strength C ∈ {0.03, 0.1, 0.3, 1} is chosen by stratified 5-fold cross-validation on the human seed, using macro-F1. Features are standardised and classes are balanced.

### 3.6 Proposed method: Diagnostic Evidence Prompting (DiE)

DiE starts from a simple observation: for annotation decisions that are hard for an LLM, simpler sub-questions are often easier. Examples are *"Does the writer express revulsion or aversion?"* or *"Is profanity used without a clear target?"*. The LLM's answers to such questions can serve as additional evidence about the label.

#### 3.6.1 Diagnostic question banks

For each task family we wrote a fixed bank of yes/no diagnostic questions before any test evaluation:

| Task family | Bank size | Question types |
|---|---|---|
| Offensive / toxic (ru2, ru5, toxic) | 10 | Insult, threat, untargeted profanity, religious target, gender target, criticism-without-insult, quotation, contempt, friendly joking, explicit vulgarity |
| Emotion | 12 | One or more questions per emotion, plus factual/neutral, blame, helplessness, anticipatory distress, gratitude and shock-vs-fear contrasts |
| RUECD | 10 | Satisfaction, defect complaint, delivery complaint, recommendation, overall unfavourable/favourable, mixed opinion, factual content, negation/sarcasm, refund/unmet expectation |

Each question is posed in a separate short prompt. The answer options are A: Yes, B: No and C: Unclear, and the answer is read by constrained scoring, giving a soft answer vector a ∈ Δ³.

#### 3.6.2 DiE v1: adaptive question selection

The original formulation (DiE v1) treats questions as noisy sensors and selects them per text.

**Answer likelihoods.** On the discovery partition, we estimate the Dirichlet-smoothed answer distribution of each question q for each class c:

  L[q, c, ·] = ( Σ_{i: yᵢ = c} a_{i,q} + 1 ) / ( n_c + 3 ).

**Error-driven ranking.** Few-shot predictions on the discovery partition give a row-normalised confusion matrix W, symmetrised and with the diagonal set to zero. Each question is scored by how well it separates the class pairs the model actually confuses:

  priority(q) = Σ_{c,c'} W_{cc'} · TV( L[q,c,·], L[q,c',·] ) / Σ W,

where TV is total-variation distance. The 2k top-ranked questions form the candidate set.

**Sequential acquisition.** Starting from the few-shot distribution p₀ = p(y | x), each step asks the remaining candidate question with the largest expected information gain:

  EIG(q) = H(p) − Σ_a P(a | q) · H(p(y | a, q)).

**Soft-evidence update.** The posterior is updated with a Jeffrey-style rule that accounts for the uncertainty in the LLM's own answer, and the process repeats for k = 3 questions.

**Learned fusion.** A logistic regression trained on the fusion partition combines three feature groups into the final label:

- the initial log-probabilities;
- the answers to the asked questions;
- indicators of which questions were asked.

#### 3.6.3 DiE v2: multi-view diagnostic evidence with seed-validated fusion

Analysis of DiE v1 (Section 4.4) showed three things:

- calibration contributed more than adaptive selection;
- fixed error-ranked questions performed as well as adaptively chosen ones;
- the benefit of questions depended strongly on the task.

DiE v2 is designed around these observations.

1. **Multi-view label evidence.** Each text is scored by three prompts: zero-shot, few-shot and retrieval few-shot. These give three label distributions that make partly independent errors.
2. **Complete diagnostic evidence.** Diagnostic prompts are short, so DiE v2 asks every question in the bank instead of a per-text subset. This also removes the sequential dependency between questions, so all prompts can be batched.
3. **Seed-validated evidence selection.** The candidate feature sets cross one choice of label view with one choice of question set:
   - label view: few-shot only, or all three views together;
   - questions: none, the top-3 error-ranked, the top-6 error-ranked, or the full bank.

   For each candidate and each C, we run stratified 5-fold cross-validation on the 200–215 non-demonstration seed items (discovery ∪ fusion). The configuration with the highest cross-validated macro-F1 is retained, with ties resolved towards the simpler candidate. The final L2-regularised logistic regression is refit on all of these items.

Because selection uses only the human seed, it is legitimate model selection and not test-set tuning. It lets the method **use diagnostic evidence only where it is supported by the human labels**, and fall back to calibrated multi-view scoring otherwise.

#### 3.6.4 Ablations

Using the same answer likelihoods and fusion protocol as DiE v1, we evaluate:

- **DiE v1** (adaptive EIG, three questions);
- **DiE v1 without learned fusion** (Bayesian posterior only);
- **fixed error-ranked questions** (the same top-3 questions for every text);
- **fixed generic questions** (the first three questions in the bank);
- **random questions** (three random candidates);
- **adaptive unfiltered** (EIG over the whole bank without error-driven pre-filtering).

### 3.7 Evaluation metrics and statistical testing

- **Primary metric:** macro-F1, chosen because several tasks are imbalanced.
- **Also reported:** accuracy, Cohen's κ against gold, Matthews correlation, per-class F1, and the invalid-output rate of the generative methods.
- **Comparisons** between DiE v2 and every other method are paired on identical test items:
  - 95% confidence intervals for the macro-F1 difference come from a paired bootstrap with 2,000 resamples;
  - significance is tested with an exact McNemar test on discordant predictions, Holm-corrected across the 15 comparisons within each model–task run.

### 3.8 Downstream utility study

To measure whether LLM labels can replace human labels for training, we train a character 2–5-gram TF-IDF logistic-regression classifier on the 250 human seed items plus the 1,000 pool items labelled by each method. All classifiers are evaluated on the same 500 gold test items. Two references bracket the result:

- **Seed only:** 250 human labels, no pool.
- **Gold oracle:** the 1,000 pool items with their true human labels, i.e. what paying annotators for 1,000 more items would achieve.

The **share of the oracle gain recovered** is

  (F1_method − F1_seed) / (F1_oracle − F1_seed).

---

## 4. Results

### 4.1 Overall annotation quality

**Table 2.** Test macro-F1 (500 items per task, 250 human labels).

**Qwen2-7B-Instruct**

| Method | ru2 | ru5 | emotion | ruecd | toxic | Mean |
|---|---|---|---|---|---|---|
| Zero-shot | 0.692 | 0.386 | 0.482 | 0.527 | 0.705 | 0.559 |
| Few-shot | 0.794 | 0.434 | 0.605 | 0.584 | 0.833 | 0.650 |
| Retrieval few-shot | 0.761 | 0.414 | 0.647 | 0.599 | 0.824 | 0.649 |
| Chain-of-thought | 0.743 | 0.410 | 0.542 | 0.591 | 0.826 | 0.622 |
| Self-consistency (3) | 0.758 | 0.384 | 0.579 | 0.615 | 0.816 | 0.630 |
| Calibrated few-shot | 0.796 | 0.456 | 0.689 | 0.627 | 0.814 | 0.676 |
| DiE v1 (adaptive EIG) | 0.769 | 0.405 | 0.702 | 0.649 | 0.807 | 0.667 |
| **DiE v2** | 0.796 | 0.444 | 0.730 | 0.627 | 0.821 | **0.684** |
| Seed TF-IDF/LR (250 labels) | 0.750 | 0.467 | 0.716 | 0.488 | 0.733 | 0.631 |
| Full-gold TF-IDF/LR (upper reference) | 0.861 | 0.715 | 0.899 | 0.690 | 0.911 | 0.815 |

**Meta-Llama-3-8B-Instruct**

| Method | ru2 | ru5 | emotion | ruecd | toxic | Mean |
|---|---|---|---|---|---|---|
| Zero-shot | 0.467 | 0.409 | 0.313 | 0.596 | 0.625 | 0.482 |
| Few-shot | 0.806 | 0.373 | 0.566 | 0.620 | 0.815 | 0.636 |
| Retrieval few-shot | 0.804 | 0.423 | 0.652 | 0.643 | 0.803 | 0.665 |
| Chain-of-thought | 0.806 | 0.423 | 0.536 | 0.649 | 0.784 | 0.640 |
| Self-consistency (3) | 0.810 | 0.447 | 0.551 | 0.630 | 0.775 | 0.643 |
| Calibrated few-shot | 0.815 | 0.522 | 0.750 | 0.622 | 0.801 | 0.702 |
| DiE v1 (adaptive EIG) | 0.819 | 0.457 | 0.745 | 0.674 | 0.781 | 0.695 |
| **DiE v2** | 0.826 | 0.504 | 0.798 | 0.661 | 0.805 | **0.719** |
| Seed TF-IDF/LR (250 labels) | 0.750 | 0.467 | 0.716 | 0.488 | 0.733 | 0.631 |
| Full-gold TF-IDF/LR (upper reference) | 0.861 | 0.715 | 0.899 | 0.690 | 0.911 | 0.815 |

Mean Cohen's κ against gold rises in the same order:

| Method | Qwen2 | Llama-3 |
|---|---|---|
| Zero-shot | 0.385 | 0.283 |
| Few-shot | 0.523 | 0.502 |
| DiE v2 | 0.548 | 0.595 |

Four observations follow from Table 2.

1. **Demonstrations matter most for the weaker zero-shot model.** Few-shot prompting improves mean macro-F1 by 0.091 for Qwen2 and by 0.154 for Llama-3. Llama-3's zero-shot labels are heavily biased: on ru2 it assigns 467 of 500 test texts to *Not abusive*, recovering only 29 of 233 abusive texts.
2. **Generative reasoning does not help annotation.** CoT and SC-3 score below few-shot for Qwen2 and only marginally above it for Llama-3. They are 5–8 points below the calibrated methods, despite being the most expensive methods (Section 4.8).
3. **Calibration on the human seed gives a large and consistent gain.**
   - Calibrated few-shot improves on raw few-shot by +0.026 (Qwen2) and +0.066 (Llama-3).
   - DiE v2 adds another +0.008 and +0.017 on top of calibrated few-shot.
   - DiE v2 is the best LLM-based annotator on average for both models.
4. **DiE v2 improves clearly on DiE v1 and on standard prompting:**
   - over DiE v1: +0.017 (Qwen2) and +0.024 (Llama-3);
   - over few-shot: +0.034 and +0.083;
   - over CoT: +0.061 and +0.079.

### 4.2 Statistical significance

Across the 70 paired comparisons per model (14 references × 5 tasks), the Holm-corrected McNemar test finds:

- **Qwen2:** DiE v2 significantly better in 17 comparisons;
- **Llama-3:** DiE v2 significantly better in 28 comparisons.

DiE v2 is never significantly worse than any LLM-based or low-budget method. The only significant losses are against the full-gold TF-IDF reference, which uses 7,000–45,000 human labels instead of 250.

The largest significant gains are on emotion:

| Model | Reference | ΔF1 | 95% CI | Holm p |
|---|---|---|---|---|
| Llama-3 | Few-shot | +0.233 | [+0.189, +0.279] | < 0.001 |
| Llama-3 | Chain-of-thought | +0.262 | [+0.215, +0.306] | < 0.001 |
| Llama-3 | Calibrated few-shot | +0.048 | [+0.016, +0.084] | 0.009 |
| Qwen2 | Few-shot | +0.124 | [+0.078, +0.172] | < 0.001 |

### 4.3 Where diagnostic evidence helps

**Table 3.** Test macro-F1 of the few-shot posterior after 0–3 adaptively selected diagnostic questions (DiE v1 evidence, Bayesian update, no learned fusion).

| Model | Questions | ru2 | ru5 | emotion | ruecd | toxic | Mean |
|---|---|---|---|---|---|---|---|
| Qwen2 | 0 | 0.794 | 0.434 | 0.605 | 0.584 | 0.833 | 0.650 |
| Qwen2 | 1 | 0.787 | 0.435 | 0.643 | 0.612 | 0.837 | 0.663 |
| Qwen2 | 2 | 0.775 | 0.451 | 0.678 | 0.641 | 0.836 | 0.676 |
| Qwen2 | 3 | 0.777 | 0.439 | 0.688 | 0.652 | 0.835 | 0.678 |
| Llama-3 | 0 | 0.806 | 0.373 | 0.566 | 0.620 | 0.815 | 0.636 |
| Llama-3 | 1 | 0.826 | 0.369 | 0.601 | 0.628 | 0.830 | 0.651 |
| Llama-3 | 2 | 0.806 | 0.408 | 0.614 | 0.634 | 0.840 | 0.661 |
| Llama-3 | 3 | 0.826 | 0.449 | 0.611 | 0.640 | 0.827 | 0.670 |

**Questions help on fine semantic distinctions.** With no learned component at all, three diagnostic questions raise emotion macro-F1 by +0.083 (Qwen2) and +0.045 (Llama-3), and sentiment by +0.068 (Qwen2). On the offensive-language and toxicity tasks the effect is small and inconsistent.

Cross-validated evidence selection in DiE v2 reproduces this pattern from the human seed alone. For Qwen2, diagnostic questions were selected only for emotion (top-6 questions); the other four tasks used calibrated label scores without questions. For Llama-3, questions were selected on all tasks: top-3 for emotion, ruecd and toxic, top-6 for ru5, and all for ru2.

The highest-ranked questions match the confusions the models made:

| Task | Model | Top-ranked questions |
|---|---|---|
| Emotion | Both | *"Does the writer express fear or worry about a possible threat?"*; Qwen2 also *"Does the writer blame someone or express hostility?"* |
| RUECD | Both | *"Does the writer express an overall unfavourable evaluation?"*; *"…an overall favourable evaluation?"* |
| ru2 | Qwen2 | *"Does the message express contempt toward a person or group?"* |
| ru2 | Llama-3 | *"Does the writer directly insult a person or group?"* |

**Per-class effect.** On Llama-3 emotion, the classes that few-shot prompting handled worst gain the most:

| Class | Few-shot F1 | DiE v2 F1 |
|---|---|---|
| Disgust | 0.217 | 0.671 |
| Neutral | 0.423 | 0.844 |
| Surprise | 0.508 | 0.756 |

### 4.4 From DiE v1 to DiE v2: what made the method better

The ablations explain the gap between the two versions.

1. **Adaptive selection was not the source of gain.** Fixed error-ranked questions matched adaptive EIG selection (Qwen2 0.670 vs 0.667; Llama-3 0.700 vs 0.695). Random questions were worse (0.651 and 0.669), which confirms that the error-driven ranking itself is useful.
2. **Calibration was the main driver.** The learned components (calibration and fusion) contributed more than the Bayesian question updates, especially for Llama-3, whose raw few-shot distributions are strongly biased.
3. **Training data for the fusion model was the bottleneck.** DiE v1 trained its fusion model on the fusion partition only, because the question likelihoods were estimated on the discovery partition. DiE v2's features do not depend on the estimated likelihoods, so it can train on both partitions. This roughly doubles the training data for the fusion model.
4. **More views and complete evidence.** Adding the zero-shot and retrieval views and asking the full bank gives the fusion model more, and more varied, evidence.
5. **Validation-based gating prevents harm.** An unconstrained version that always used questions with all three views scored 0.762 on Qwen2-ru2, compared with 0.796 for calibrated few-shot. Its cross-validated seed score (0.764 vs 0.794) predicted this loss. Letting the seed choose the evidence removed the degradation without any access to test data.

Together these changes raised mean macro-F1 from 0.667 to 0.684 (Qwen2) and from 0.695 to 0.719 (Llama-3) on identical test data.

### 4.5 Quality of the annotated pool

On the 1,000-item annotation pool, scored against hidden gold labels, the ranking of methods is the same as on the test set:

| Method | Qwen2 | Llama-3 |
|---|---|---|
| Zero-shot | 0.558 | 0.474 |
| Few-shot | 0.640 | 0.622 |
| DiE v2 | 0.681 | 0.699 |

This confirms that the test-set conclusions hold for the material that would actually be released as annotations.

### 4.6 Sensitivity to prompt format and output parsing

In a preliminary configuration (100 human labels, 200 test items per task), we compared two prompt formats:

- **Single message:** all demonstrations concatenated inside one user message.
- **Multi-turn:** each demonstration presented as a separate user/assistant turn.

With the single-message format, Llama-3's mean few-shot macro-F1 was 0.21. With the multi-turn format it rose to 0.63, and Llama-3 CoT rose from 0.03 to 0.61. Adding or removing a single newline in the zero-shot template changed Llama-3 zero-shot F1 by about 0.10.

Output parsing had a similar effect. With a line-anchored `Final: X` parser and a 96-token limit:

- up to 56% of Qwen2 CoT outputs were unparseable;
- many of these outputs did contain an answer, written as `**Final: B**` or `Final answer: B (label)`.

With a 256-token limit and a format-tolerant parser, the invalid-output rate fell to at most 0.2% for every task and model. Qwen2 CoT on ru2, for example, rose from 0.560 (32.6% invalid) to 0.743. Constrained scoring, as used by DiE and the calibrated methods, is immune to both problems by construction.

### 4.7 Downstream utility of LLM labels

**Table 4.** Macro-F1 of a TF-IDF/LR classifier trained on 250 human labels plus 1,000 pool items labelled by each source (mean over five tasks).

| Training labels | Qwen2 | Llama-3 |
|---|---|---|
| 250 human labels only | 0.631 | 0.631 |
| + 1,000 zero-shot labels | 0.650 | 0.605 |
| + 1,000 few-shot labels | 0.671 | 0.673 |
| + 1,000 DiE v2 labels | 0.688 | 0.703 |
| + 1,000 human labels (oracle) | 0.718 | 0.718 |
| **Share of oracle gain recovered by DiE v2** | **66%** | **84%** |

The quality of the label source matters:

- Llama-3 zero-shot labels **reduce** downstream performance below the seed-only classifier (0.605 vs 0.631).
- DiE labels recover two-thirds to over four-fifths of the improvement that 1,000 additional human labels would provide, with no additional human annotation.
- On RUECD, classifiers trained on LLM labels outperform those trained on the gold oracle labels (DiE v2: 0.551 with Qwen2 and 0.563 with Llama-3; oracle: 0.526). This suggests substantial noise in the RUECD gold labels.

### 4.8 Computational cost

For Llama-3, the complete seed-42 study took about 3.3 GPU-hours on one 20 GB GPU. It covered all five tasks, all methods, 500 test and 1,000 pool items per task, and about 28.7 M input tokens. Approximate GPU time per annotated text:

| Component | GPU time per text |
|---|---|
| Zero-shot scoring | 0.05 s |
| Few-shot scoring | 0.18 s |
| Retrieval few-shot | 0.23 s |
| Full diagnostic bank | 0.33 s |
| **DiE v2 total** | **≈ 0.8 s** |
| CoT (256 tokens) | 0.6 s |
| SC-3 | 1.5 s |

DiE v2 therefore costs about the same order as one generated reasoning chain and about half as much as self-consistency, while being substantially more accurate than both. At these rates, a corpus of 100,000 texts can be annotated in about 12–22 GPU-hours on a single consumer-grade GPU. Labelling the same corpus by hand would require the equivalent number of human annotation hours.

---

## 5. Discussion

**Calibration on a small human seed is the key ingredient.** Raw LLM label probabilities are systematically biased. Llama-3 zero-shot assigns 93% of ru2 texts to the non-abusive class. Few-shot Llama-3 on emotion predicts *surprise* for 167 of 500 texts and *disgust* for only 14. A logistic calibrator trained on a few hundred human labels corrects much of this bias. Combining several prompt views corrects more, because each prompt fails in different ways. This explains why the calibrated methods dominate both raw prompting and generative reasoning.

**Diagnostic questions are task-dependent evidence.** For emotion and sentiment, where categories are close in meaning, yes/no questions isolate the cue that separates confusable classes, and they improve the uncalibrated posterior substantially. For offensive language and toxicity, the label decision already rests on explicit lexical cues, which the label prompt captures, so the questions add little. Once the label scores are calibrated, the questions add a smaller gain on top. Seed-validated gating makes this an advantage rather than a risk: the method spends its question budget only where the human seed indicates a benefit.

**Generative reasoning is a poor fit for annotation at this scale.** For 7–8B models, CoT and self-consistency were less accurate, slower and less robust than constrained scoring. Their apparent performance depended strongly on output-format details, such as the token limit and the parsing rule.

**Dataset quality limits what can be concluded.** The leakage and contamination problems we found in public Roman Urdu corpora would have inflated test scores and blurred the definition of the toxicity label had they gone uncorrected. Two signs of gold-label validity problems remain even after correction:

- On RUEmoCorp, a supervised character n-gram model reaches 0.899 macro-F1, far above what the reported human agreement (Fleiss κ = 0.66) would allow. This suggests the released labels are lexically driven.
- On RUECD, LLM labels train better classifiers than the gold labels do.

The results on these two tasks therefore measure agreement with the released labels, which may differ from agreement with careful human judgement.

### 5.1 Limitations

- Results are reported for one human-seed sample (seed 42) and one seed budget (250 labels per task).
- Both models are 7–8B parameters and 4-bit quantised. Larger or full-precision models may behave differently.
- No independent human re-annotation was performed, so the human-agreement ceiling for each corpus is not measured directly.
- The diagnostic question banks were written by hand in English. Their design affects DiE, and automatic question generation was not explored.
- Holm correction is applied within each model–task run, not across the full set of hypotheses.

---

## 6. Conclusion

We asked whether open-weight LLMs, guided by a small human-labelled seed, can annotate Roman Urdu text at a quality close enough to human labelling to reduce annotation cost. The study covered four public corpora and five tasks: binary and fine-grained offensive language, emotion, sentiment and toxicity. It used two 7–8B models and compared fifteen annotation strategies under an identical 250-label budget.

**What we did.**
- Audited and cleaned the public Roman Urdu corpora, correcting duplicated and misaligned partitions, cross-corpus contamination and near-duplicate leakage.
- Built a single reproducible annotation protocol that gives every method the same human seed and evaluates it on identical test items, both intrinsically and through a downstream classifier.
- Proposed Diagnostic Evidence Prompting and refined it from an adaptive information-gain design (DiE v1) into a multi-view, seed-validated fusion method (DiE v2).

**What we found.**
1. With only 250 human labels per task, DiE v2 reaches mean macro-F1 of 0.684 (Qwen2) and 0.719 (Llama-3).
   - They improve on standard few-shot prompting by up to 8.5 points, and on chain-of-thought and self-consistency by 5–8 points.
   - On emotion with Llama-3, the improvement over few-shot is 23 points.
2. Classifiers trained on DiE labels recover 66–84% of the improvement that 1,000 additional human labels would bring. This makes LLM annotation a practical way to multiply a small human budget.
3. The decisive factor is not the reasoning style but calibration of the LLM's label probabilities against the human seed, together with combining several prompt views.
4. Diagnostic yes/no questions help where classes are semantically close (emotion and sentiment) and not where decisions rest on explicit lexical cues (abuse and toxicity). Letting the human seed decide when to use them prevents the losses that unconditional use causes.
5. Prompt format and output parsing can change measured LLM annotation quality by more than 40 F1 points. Published LLM-annotation results that do not control for these factors should be interpreted with caution.

**Contributions.**
1. **A complete, reproducible framework for low-cost Roman Urdu annotation with open-weight LLMs.** It covers data auditing, a fixed human-seed protocol, constrained label scoring, calibration, diagnostic evidence, statistical testing and downstream evaluation. It runs on a single consumer GPU.
2. **Diagnostic Evidence Prompting (DiE).**
   - Annotation is decomposed into LLM-answered diagnostic questions, ranked by how well they separate the classes a model actually confuses.
   - The answers are combined with multi-view label scores in a fusion model whose evidence set is selected on the human seed alone.
   - To our knowledge, this is the first annotation method for Roman Urdu that uses error-driven diagnostic sub-questions and validates their use per task.
3. **The first systematic comparison of LLM annotation strategies for Roman Urdu across five tasks.** It spans zero-shot, few-shot, retrieval, calibrated, reasoning, self-consistency and diagnostic methods, with paired significance testing and downstream utility measurement. It shows that seed-calibrated scoring, not generative reasoning, is the most effective and economical choice.
4. **Evidence on when diagnostic questions help.** They improve annotation of semantically fine-grained categories (emotion, sentiment) and not lexically grounded ones (abuse, toxicity). This guides where decomposition-based prompting is worth its cost.
5. **A data-quality audit of public Roman Urdu corpora, with corrected splits.** It documents a duplicated validation partition and misaligned coarse/fine partitions in RUHSOLD, more than 16,000 RUECD reviews inside the toxic corpus, near-duplicate leakage affecting over a quarter of RUEmoCorp test items, and indications of lexically driven or noisy gold labels.
6. **A quantified cost–quality trade-off for replacing human annotation.** We report the share of human-label value recovered by LLM labels and the GPU time per annotated text, giving practitioners a concrete basis for annotation budgeting in low-resource languages.

**What is new.** Previous work on Roman Urdu has largely relied on fully human-annotated corpora, or has evaluated single prompting strategies in isolation. This work instead:

- treats LLM annotation as a **budgeted human–LLM pipeline**;
- introduces **error-driven diagnostic evidence with seed-validated gating**;
- shows that a few hundred human labels, used to **calibrate and combine** LLM evidence rather than as in-context examples alone, recover most of the value of a much larger human annotation effort;
- releases **corrected versions** of the standard Roman Urdu benchmarks.

These results show that, for low-resource and non-standard scripts such as Roman Urdu, the cost of building labelled corpora can be cut substantially without giving up the quality needed to train reliable downstream classifiers.
