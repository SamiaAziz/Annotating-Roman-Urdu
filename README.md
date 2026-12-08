# DiE-Prompt — Roman Urdu LLM annotation study

## v2 changes (data audit fixes, larger runs, DiE v2)

Data (`DATA_VERSION = v2-neardup`, splits are cached in `<out>/splits` and reused only for the same version):
- **RUHSOLD ru5 validation = train copy:** the duplicated file is dropped and a stratified 10% is carved from train (fallback only).
- **RUHSOLD ru2/ru5 split misalignment:** every ru5 text is also in ru2, so ru5 now takes ru2's official split for each shared text (`split_realigned_to_ru2` in `dataset_audit.csv`; 0 mismatches remain).
- **Toxic corpus contains RUECD reviews:** exact copies (9,812) and near-copies at cosine ≥ 0.8 on char 3–5-gram TF-IDF (6,556 more) of earlier corpora are removed (`cross_corpus_near_dup_removed`).
- **Near-duplicate leakage (RUEmoCorp: 27% of test items had a near-copy in train):** near-duplicate groups are connected components at cosine ≥ 0.8 (`DIE_NEAR_DUP`). Unsplit corpora use a stratified *group* 80/10/10 split. Official splits keep each group in its highest-priority split. Test items with a train near-copy are now ≤ 0.9% for every task.
- RUEmoCorp label validity cannot be fixed in code. With leakage removed, full-gold TF-IDF still scores 0.90 macro-F1, so the labels are lexically predictable. Report this as a limitation.

Prompting and baselines:
- The chat-turn demonstration format is now the default (`DIE_DEMO_FORMAT=inline` restores the original).
- CoT/self-consistency get 256 new tokens (`DIE_COT_TOKENS`), and the `Final:` parser accepts `**Final: B**` / `Final answer: B (label)`.
- Self-consistency samples are batched (`num_return_sequences`).
- Calibrated baselines and DiE are trained on the same human seed (discovery + fusion partitions), with C chosen by 5-fold CV on that seed.

DiE v2 (`die_prompt`):
- Every text is scored by zero-shot, few-shot and retrieval few-shot prompts, and answers the whole diagnostic bank (short prompts).
- The fused feature set is chosen by 5-fold CV **on the human seed only**, from these options: the few-shot view or all three views, combined with no questions or the top-3/top-6/all error-ranked questions. The L2 strength is chosen the same way.
- Diagnostic evidence is therefore only used where it validates on the seed. The chosen configuration is saved in `protocol.json` and `fusion_selection_cv.csv`.
- The v1 method (adaptive EIG, 3 questions) is kept as the ablation `die_adaptive_eig`, alongside the other question ablations.

Run size: the `--preset extended` run uses 250 human labels, 500 test and 1,000 pool texts per task, and 2,000 bootstrap samples. CoT/self-consistency run on test only unless `--pool-reasoning` is set. The script is `run_v2.sh`, and figures come from `python v2_figures.py results_v2 results_fixed`.

This repository implements **Diagnostic Evidence Prompting** with confusion-weighted question-bank selection, sequential expected-information-gain acquisition, and learned evidence fusion. No spelling-variation experiment, spelling rewriting, or human-routing method is included. All experimental predictions require genuine CUDA model inference. The unit tests use small mathematical fixtures only; they do not produce research results.

## Datasets and models

| Task key | Source | Nominal records | Labels |
|---|---|---:|---|
| ru2 | [RUHSOLD](https://github.com/haroonshakeel/roman_urdu_hate_speech) | 10,012 | Abusive, Not abusive |
| ru5 | same corpus, different task | shared | Abusive, Not abusive, Religious hate, Sexual hate (sexism), Profane |
| emotion | [RUEmoCorp](https://huggingface.co/datasets/Khubaib01/RUEmoCorp), `RUEmoCorpus.csv` | 28,000 | anger, disgust, fear, happy, neutral, sad, surprise |
| ruecd | [RUECD](https://github.com/bilalbaloch1/RU-BiSLTM), `RUECD.csv` | 26,824 (reported nominal size; check audit) | negative, positive, neutral |
| toxic | [Roman Urdu Toxic Corpus](https://huggingface.co/datasets/hafiz-hassaan-saeed/Roman-Urdu-Toxic-Corpus) | 72,771 | normal, toxic |

The annotated RUEmoCorp CSV is used instead of the 134K machine-labeled silver subset; the source card gives two equivalent label naming conventions (`joy`/`happy`, `sadness`/`sad`, `none`/`neutral`). The mapping is explicit; unknown labels stop execution. The new toxic corpus is the 72,771-row author-hosted HF release (see also the [PURUTT paper](https://ieeexplore.ieee.org/document/10856102/)); it is not the previously suggested 30K corpus. Distinguish toxic language from identity-targeted hate. The two RUHSOLD tasks share records, so do not treat them as independent corpora in significance claims. Four distinct corpora, five classification tasks, 137,607 nominal source rows if all stated nominal counts hold. Actual counts are emitted after auditing.

Two frozen open-weight checkpoints: `Qwen/Qwen2-7B-Instruct` and `meta-llama/Meta-Llama-3-8B-Instruct`. Llama requires accepting its license/access request and an HF read token. Qwen is not gated. The same checkpoints are used for both the new study and the selected subset of the published baseline.

## Install and run

Use Python 3.10–3.12, CUDA-enabled PyTorch, Git and internet access. Recommended GPU: A100 40GB (BF16); use 4-bit NF4 on memory-constrained GPUs. Load one model at a time. On a local machine, install the CUDA build of PyTorch suitable for your driver first, then:

```bash
pip install -r requirements.txt
python -m unittest -v test_study
# login or set HF_TOKEN in your environment; do not commit tokens
python study.py --stage prepare --out results
# Real small pilot on both models and all tasks
python study.py --stage experiment --preset pilot --precision 4bit --batch 4 --out results
# Reproduce selected EACL experiments (full original RUHSOLD test sets)
python study.py --stage reproduce --precision bf16 --batch 2 --out results
# Main research run: all official/constructed test examples, 2,000 pool examples per task,
# two seeds sizes and three random seeds by default. Start with one seed/budget if needed.
python study.py --stage experiment --preset conference --precision bf16 --batch 4 --seed-budgets 500 --seeds 42 --out results
# Repeat with 250/500 seed sizes and seeds 42/43/44 for a paper-quality comparison
python study.py --stage experiment --preset conference --precision bf16 --batch 4 --out results
# Full eligible train-pool and test annotations (very computationally expensive)
python study.py --stage experiment --preset full --seed-budgets 500 --seeds 42 --precision bf16 --batch 4 --out results_full
python study.py --stage collect --out results
```

The notebook contains the same stages. For a T4, replace BF16 with `4bit` (document deviation); reduce batch to 1–2 if memory is exhausted. Sampled CoT is run one example at a time for deterministic cache reuse; generation is expensive. Use `--models qwen2` or `--models llama3` to split GPU sessions, preserving the same results folder. `--tasks ru2 ru5 emotion ruecd toxic` is the default. If using a subset, run it in a separate results directory because cross-corpus deduplication depends on included corpora. `--repro-cap` is only for a pilot, **not** a valid reproduction comparison. `--question-budget 1`, `3`, `5` can be used for sensitivity runs. Do not merge different precision, question budget or sample size as if one experiment. Results aggregation exports run paths; the convenience graphs average runs and should be filtered to a single comparable protocol before publication.

## Data cleaning and split policy

NFKC normalization, URL/user placeholders, control-character removal, whitespace normalization. Keep case in the model input, retain negation, emoji, punctuation, code-switching and spelling. Case-fold only the deduplication key. Drop blank inputs and within-task label-conflicting duplicate groups; keep test before validation before train when identical rows overlap. Remove exact normalized overlap from later *distinct* corpora in the listed canonical order. No automatic label rewriting beyond documented aliases; no test-derived lexicon. RUHSOLD original partitions preserved for the extension except transparent deduplication/filtering. RUEmoCorp released CSV, RUECD and toxic corpus use deterministic stratified 80/10/10 splits; do not claim the original author split for these. Validation is held out; all choices in the main protocol are fixed before testing. Record IDs, source hashes and HF revision SHAs, split/label counts, sizes, and data-removal audit are saved. No synthetic or random-label fallback.

If RUECD column names differ, specify `RUECD_TEXT_COL` and `RUECD_LABEL_COL` environment variables after inspecting the author CSV. The original label mapping is 0=negative, 1=positive, 2=neutral. The code must fail rather than silently select a wrong label column or drop unknown labels. Review actual data-loading output before long GPU runs. Exact overlap checks are not near-duplicate detection; consider a separate near-duplicate audit before publication.

## Reproduction (EACL 2026)

I. Maab, U. Haider, and J. Yamagishi, “Prompt-driven Detection of Offensive Urdu Language using Large Language Models,” EACL 2026, pp. 4302–4327. https://aclanthology.org/2026.eacl-long.201/. Official repo: https://github.com/nii-yamagishilab/offensive-urdu-language-detection.

Run the English zero- and few-shot subset of Table 2, both RUHSOLD tasks and both selected models (eight cells). Original untouched test partitions, original checkpoints, official prompt templates and official parser functions from a cloned repository, official generation length, deterministic decoding. The implementation uses batched Hugging Face inference, so execution differs from the single-example official runner. Record commit, prompts, precision and model revisions; 4-bit is an additional deviation. If no unique official few-shot template is present, the code attempts to extract the published demonstrations from Table 10 in the paper PDF and inserts them into the corresponding official zero-shot prompt. This is explicitly a **reconstructed** prompt format, not exact reproduction. PDF extraction is not validated against the live PDF here; the code checks that it obtains exactly nine examples and otherwise stops. If needed supply the exact templates via `MAAB_COARSE_FEW_PROMPT` and `MAAB_FINE_FEW_PROMPT`; never substitute random examples while claiming exact reproduction. The original examples may overlap test records (one published coarse demonstration resembles a test item); output includes an overlap audit and an F1 sensitivity excluding matched rows. Keep main reproduction full and unmodified for comparability. Report both published F1/accuracy and actual computed values, including deltas. Never claim reproduction successful until executed and compared. Published numbers are from Table 2, Appendix A identifies macro-F1.

## Proposed method and fair comparisons

A human-designed, frozen task-specific bank of semantic questions is ranked by class-pair answer separability weighted by errors in few-shot predictions on the discovery partition. This is **error-driven selection**, not automatic generation of new questions. The balanced human-label budget is divided into demonstration, discovery and fusion partitions. All methods receive the same seed budget; fixed few-shot and retrieval share the demonstration subpartition; seed-only lexical supervised baseline receives the full seed. This protocol assumes class-balanced labeled acquisition is possible. Report the actual budget; no label leakage from test or pool. Estimate smoothed categorical P(answer | class, question) from discovery labels and LLM soft scores. For each new text, ask up to k questions sequentially, selecting the remaining question with maximum expected entropy reduction, updating the class posterior using soft diagnostic answers. Train regularized logistic regression on disjoint fusion examples using initial label log scores, selected diagnostic answer distributions and missing-question indicators. No LLM fine-tuning. Conditional independence is a heuristic and not established as a true data-generating process.

Methods on the same held-out texts and same pool: zero-shot, fixed few-shot, retrieval few-shot, greedy chain-of-thought, three-sample self-consistency, calibrated few-shot, DiE-Prompt, fixed generic questions, fixed error-ranked questions, random questions, adaptive unfiltered question bank, DiE without learned fusion, seed character TF-IDF/LR. Full-gold TF-IDF/LR is an upper-resource reference, not a fair low-budget baseline. All diagnostic ablations use the same number of questions. CoT/self-consistency use generated text and strict parsing; malformed predictions count as errors, while constrained label scoring always produces a valid category (it may force a poor prediction). Both are reported. The self-consistency tie resolves to lowest label index; report this as a potential bias. Compare resource costs, not just F1.

Downstream study: same gold seed + identical annotated pool IDs, character TF-IDF/LR trained separately on each method's labels; same independent gold test. Invalid generated labels receive the same fixed few-shot fallback in downstream training only (reported counts). Gold-oracle and seed-only references included. This tests utility, not measured human time savings. For the strongest paper add a fresh multilingual XLM-R-base downstream classifier under matched training settings and a blinded independent human error audit. These are not implemented here; TF-IDF is the current downstream learner. Additional near-duplicate grouping, prompt-language comparison or cross-domain transfer are optional; not necessary before core results. Do not claim global novelty without related-work review against CHiLL, ambiguity/confusion-aware ICL and adaptive question selection.

## Results

- `dataset_audit.csv`, `class_counts.csv`, `text_stats.csv`, `raw_hashes.json`, `sources/`, `splits/`.
- `all_reproduction.csv`, `repro_summary_*.csv`, raw predictions and template provenance.
- `runs/<model>/<task>/<protocol>/`: frozen IDs and seed budgets, question ranking, answer likelihood matrices, predicted labels, DiE answer probabilities, per-class metrics, confusion matrices, exact McNemar tests and Holm-adjusted p-values within each run, paired bootstrap 95% CIs for macro-F1 differences, annotation pool metrics, downstream metrics, case-level corrected/regressed error categories, token counts/runtime and peak GPU allocation.
- `all_*.csv` aggregate exports and generated class distribution, macro-F1 and downstream graphs. Statistical comparisons are paired across examples; seeds share test items and are not independent observations. Treat Holm correction as within-run, not across all study hypotheses; select a primary comparison beforehand. Runtime reflects cache hits vs misses; use clean cache for throughput benchmarks.

Important: No real model or dataset download could be run in the authoring environment. Nine CPU unit tests passed and Python syntax/CLI were checked. First real run must verify downloaded schemas, official repository assets, appendix extraction if needed, GPU inference and all output files. No results have been fabricated. Do not submit a paper with expected improvements as observed findings. Put the final GitHub link on the last line of the abstract as Task 3 requires. Raw annotations may contain toxic content or personal information; review data licenses/privacy before publishing individual text examples, and prefer summary metrics and hashed IDs in the public repo.

## Data in this repository

Dataset copies and files holding the original texts are not included, because the datasets belong to their original authors. These are the `splits/` folders, the `raw/` folders, and the `test_annotations.csv`, `pool_annotations.csv` and `error_analysis.csv` files in each run, plus the `repro_*_bf16_*.csv` files.

The metric tables, figures and reports are all included. To re-create the data, download the datasets from their original sources. The code for Maab et al. (EACL 2026) is at https://github.com/nii-yamagishilab/offensive-urdu-language-detection (commit dd2e928).
