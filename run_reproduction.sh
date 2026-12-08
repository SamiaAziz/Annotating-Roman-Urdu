#!/bin/bash
# Reproduce Maab et al. (EACL 2026) Table 2, English prompts: {Qwen2-7B, Llama-3-8B} x {coarse, fine} x {zero, few}.
# Full original RUHSOLD test sets, official prompts/parsers (cloned repo), bf16 as in the official configs, one example at a time.
cd /home/samia-aziz/Desktop/GENAI
while pgrep -f run_v2_seeds.sh >/dev/null; do sleep 120; done   # wait for the seed 43/44 runs to free the GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LLAMA3_SOURCE_REPO=NousResearch/Meta-Llama-3-8B-Instruct
export MAAB_COARSE_FEW_PROMPT=$PWD/results_v2/baseline_prompts/coarse_few_appendix_reconstructed_table10.txt
export MAAB_FINE_FEW_PROMPT=$PWD/results_v2/baseline_prompts/fine_few_appendix_reconstructed_table10.txt
PY=/home/samia-aziz/Desktop/NLP/.venv/bin/python
for m in qwen2 llama3; do
  $PY -u study.py --stage reproduce --precision bf16 --batch 1 --models $m --maab-repo results_v2/official_maab --out results_v2 > results_v2/repro_$m.log 2>&1 || echo "$m FAILED" >> results_v2/repro_$m.log
done
