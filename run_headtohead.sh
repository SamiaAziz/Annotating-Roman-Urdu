#!/bin/bash
# Head-to-head on the full cleaned RUHSOLD test sets: Maab et al. (2026) prompts vs our methods, same model, same 4-bit precision, same texts.
cd /home/samia-aziz/Desktop/GENAI
while pgrep -f run_reproduction.sh >/dev/null; do sleep 60; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LLAMA3_SOURCE_REPO=NousResearch/Meta-Llama-3-8B-Instruct
export MAAB_REPO=$PWD/results_v2/official_maab
export MAAB_COARSE_FEW_PROMPT=$PWD/results_v2/baseline_prompts/coarse_few_appendix_reconstructed_table10.txt
export MAAB_FINE_FEW_PROMPT=$PWD/results_v2/baseline_prompts/fine_few_appendix_reconstructed_table10.txt
export DIE_SKIP_REASONING=1
PY=/home/samia-aziz/Desktop/NLP/.venv/bin/python
for m in qwen2 llama3; do
  $PY -u study.py --stage experiment --tasks ru2 ru5 --preset extended --test-cap 100000 --pool-cap 1000 --seeds 42 --precision 4bit --batch 16 --models $m --out results_ruhsold_full > results_ruhsold_full/run_$m.log 2>&1 || echo "$m FAILED" >> results_ruhsold_full/run_$m.log
done
