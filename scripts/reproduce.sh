#!/bin/bash
# One command from a clean checkout to every number in the paper, on the Academy cluster.
# Run it in the JupyterLab terminal from the repository root:
#   bash scripts/reproduce.sh
# 1. installs the pinned environment (skipped when torch + transformers are already there),
# 2. downloads the three encoders into .hf_cache (the terminal has internet, GPU jobs do not),
# 3. submits scripts/pipeline.sh, which runs every stage and resubmits itself until done.
# Progress: squeue --me ; tail -f slurm-triage-pipeline-<job>.out ; python -m src.pipeline --list
# Results: runs/final/results.json, runs/final/summary.md, report/generated/, report/figures/.
# The raw CSV must be at data/raw/ (see README) unless data/processed/ was uploaded.

set -euo pipefail
cd "$(dirname "$0")/.."

if ! python -c "import torch, transformers" 2>/dev/null; then
  pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
  pip install -r requirements-gpu.txt
fi
if [ ! -f data/processed/main.parquet ] && [ ! -f data/raw/CCDB_Export_1_December_2011_through_April_2018.csv ]; then
  echo "missing data: put the CFPB export in data/raw/ or upload data/processed/ (README, Getting the data)" >&2
  exit 1
fi
if [ ! -f runs/e1_tfidf_logreg/preds_val.npz ]; then
  echo "warning: runs/e1_tfidf_logreg/preds_val.npz is missing (prediction files are git-ignored)." >&2
  echo "         Upload it from the laptop, or the E1 rows of the validation comparison stay empty." >&2
fi
# The GPU jobs read models from $PWD/.hf_cache (scripts/pipeline.sh): download into the same folder,
# even if the terminal already sets HF_HOME to somewhere else.
export HF_HOME="$PWD/.hf_cache"
python -m src.models.download
sbatch scripts/pipeline.sh
squeue --me
