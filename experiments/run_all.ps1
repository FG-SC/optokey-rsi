# End-to-end reproduction of the optokey-rsi experiment on CPU (Windows/PowerShell).
# Usage: powershell -ExecutionPolicy Bypass -File experiments\run_all.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = (Get-Location).Path
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TOKENIZERS_PARALLELISM = "false"

Write-Host "== step 0/3: fetch model weights (idempotent) =="
python tools/fetch_assets.py --repo EleutherAI/pythia-70m-deduped --out assets/models/pythia-70m-deduped
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python tools/fetch_assets.py --repo openai-community/gpt2 --out assets/models/gpt2
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "== step 1/3: generate contrastive data + RSI lineages (Pythia-70M, conditions A and B) =="
python experiments/run_pipeline.py --config configs/pythia70m_rsi.yaml
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "== step 2/3: cross-family lineage (GPT-2, condition B) + cross-family injection =="
python experiments/run_pipeline.py --config configs/cross_family.yaml
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "== step 3/3: figures =="
python experiments/plot_results.py --metrics results/metrics.json --figures results/figures
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "done -> results/metrics.json, results/figures/"
