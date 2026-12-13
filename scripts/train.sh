#!/bin/bash
#SBATCH --job-name=triage-train
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm-%x-%j.out
#
# Fine-tune one model on one 20 GB A100 slice. Submit from the repository root:
#   sbatch scripts/train.sh configs/e3_deberta_mtl.yaml
#   sbatch --job-name=e5-s2 scripts/train.sh configs/e4_deberta_hier.yaml --seed 2
# Everything after the config goes to src.models.train (--seed N, --set key=value, --restart).
#
# Time limit: train.py checkpoints ~10 min before --time runs out and exits with code 75; this
# script then resubmits itself with the same arguments and the new job resumes. Resubmitting by
# hand also resumes. A run that already finished is not retrained (pass --restart for that).

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}"
CONFIG="${1:?usage: sbatch scripts/train.sh <config.yaml> [train.py arguments]}"
shift

# The job inherits the environment of the terminal it was submitted from (team venv included).
# To use a specific virtual environment instead: sbatch --export=ALL,VENV=/path/to/venv ...
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi

export HF_HOME="$PWD/.hf_cache"   # filled beforehand by: python -m src.models.download
export HF_HUB_OFFLINE=1           # never wait on the network inside a GPU job
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "job ${SLURM_JOB_ID} on $(hostname) at $(date '+%F %T'): $CONFIG $*"
nvidia-smi -L
python -m src.models.train --config "$CONFIG" "$@"
rc=$?

if [ "$rc" -eq 75 ]; then
  args=()
  for x in "$@"; do [ "$x" != "--restart" ] && args+=("$x"); done   # resume, never restart again
  echo "time limit reached: resubmitting to resume from the checkpoint"
  sbatch --job-name="${SLURM_JOB_NAME}" scripts/train.sh "$CONFIG" ${args[@]+"${args[@]}"}
  exit 0
fi
exit "$rc"
