#!/bin/bash
#SBATCH --job-name=triage-smoke
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:25:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm-%x-%j.out
#
# Pipeline and memory check on the small debug slice (the manual asks to keep these under 30 min).
# One epoch on 1,024 training rows per model at the full max_len and batch size, so the
# "mem ... GB" lines in the log show the real peak GPU memory. Submit from the repository root:
#   sbatch scripts/smoke_gpu.sh
# Results go to runs/*_smoke/ (no leaderboard entry).

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}"
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
export HF_HOME="$PWD/.hf_cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

nvidia-smi -L
for cfg in e4_deberta_hier e3_deberta_mtl e2_roberta e2_bert; do
  echo "=== smoke: $cfg"
  python -m src.models.train --config "configs/$cfg.yaml" --smoke --restart || exit 1
done
echo "smoke test passed"
