#!/bin/bash
# Queue all E2-E4 training runs. The team has one fast slice, so Slurm runs them one after another
# (waiting jobs show reason AssocGrpGRES). Uses 6 of the team's 8 submission slots: tell your
# teammates before running this.
#   bash scripts/submit_e2_e4.sh
# Main comparison first (E3 vs E4), then the transformer baselines, then the ablations.

set -euo pipefail
cd "$(dirname "$0")/.."

submit() {  # submit <config name> <time limit>
  sbatch --job-name="$1" --time="$2" scripts/train.sh "configs/$1.yaml"
}
submit e3_deberta_mtl          03:00:00
submit e4_deberta_hier         03:00:00
submit e2_roberta              02:00:00
submit e2_bert                 02:00:00
submit e3_deberta_issue_only   03:00:00
submit e4_deberta_consistency  03:00:00
squeue --me
