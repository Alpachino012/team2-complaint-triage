#!/bin/bash
#SBATCH --job-name=triage-pipeline
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=slurm-%x-%j.out
#SBATCH --signal=B:USR1@420
#
# The whole project as one self-resubmitting Slurm job (src/pipeline.py): data -> E1 -> E2-E5 training
# -> predictions (test period last) -> E9 active learning, retraining study, explanations -> analysis.
# Finished steps are skipped, so a resubmitted job continues where the previous one stopped.
#   sbatch scripts/pipeline.sh                  # everything
#   sbatch scripts/pipeline.sh --only train     # one stage (see python -m src.pipeline --list)
# A step that reaches the time limit exits with code 75 and this script queues the next job. As a
# fallback, Slurm sends USR1 seven minutes before --time and the script queues the next job then.
# One job at a time: the team has one fast slice, and this uses 1 of its 8 submission slots.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}"
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
export HF_HOME="$PWD/.hf_cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

echo "job ${SLURM_JOB_ID} on $(hostname) at $(date '+%F %T'): pipeline $*"
nvidia-smi -L

queued=0
resubmit() {
  if [ "$queued" -eq 0 ]; then
    queued=1
    echo "queueing the next pipeline job to continue"
    sbatch --job-name="${SLURM_JOB_NAME}" scripts/pipeline.sh "$@"
  fi
}
trap 'resubmit "$@"' USR1

python -m src.pipeline "$@" &
pid=$!
while true; do
  wait "$pid"; rc=$?
  kill -0 "$pid" 2>/dev/null || break   # wait returns early when the USR1 trap fires
done

if [ "$rc" -eq 75 ]; then resubmit "$@"; exit 0; fi
if [ "$queued" -eq 1 ] && [ "$rc" -ne 0 ]; then exit 0; fi   # killed at the limit after queueing the next job
exit "$rc"
