#!/bin/bash
# Extended run: 250 human labels, 500 test + 1000 pool texts per task, both models.
cd /home/samia-aziz/Desktop/GENAI
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LLAMA3_SOURCE_REPO=NousResearch/Meta-Llama-3-8B-Instruct
PY=/home/samia-aziz/Desktop/NLP/.venv/bin/python
for m in qwen2 llama3; do
  $PY -u study.py --stage experiment --preset extended --seeds 43 44 --precision 4bit --batch 16 --models $m --out results_v2 > results_v2/run_seeds_$m.log 2>&1 || echo "$m FAILED" >> results_v2/run_$m.log
done
