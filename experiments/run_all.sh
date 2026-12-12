#!/usr/bin/env bash
# End-to-end reproduction of the optokey-rsi experiment on CPU.
# Usage: bash experiments/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

echo "== step 0/3: fetch model weights (idempotent) =="
python tools/fetch_assets.py --repo EleutherAI/pythia-70m-deduped --out assets/models/pythia-70m-deduped
python tools/fetch_assets.py --repo openai-community/gpt2 --out assets/models/gpt2

echo "== step 1/3: generate contrastive data + RSI lineages (Pythia-70M, conditions A and B) =="
python experiments/run_pipeline.py --config configs/pythia70m_rsi.yaml

echo "== step 2/3: cross-family lineage (GPT-2, condition B) + cross-family injection =="
python experiments/run_pipeline.py --config configs/cross_family.yaml

echo "== step 3/3: figures =="
python experiments/plot_results.py --metrics results/metrics.json --figures results/figures
echo "done -> results/metrics.json, results/figures/"
