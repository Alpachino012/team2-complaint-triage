#!/bin/bash
# Step 2 of the improvement plan: each recipe change on seeds 1 and 2, for a paired comparison with the
# existing e4_deberta_hier_s1 / _s2 runs (keep a change only if it wins on both seeds; seed noise on
# mean macro-F1 is about 2 points). The team has one fast slice, so Slurm runs the jobs one after
# another. Three recipes x two seeds use 6 of the team's 8 submission slots: tell your teammates first.
#   bash scripts/submit_step2.sh                                          # all three changes
#   bash scripts/submit_step2.sh e4_deberta_hier_cw e4_deberta_hier_subw  # without 5 epochs
# Each run writes runs/<config>_s<seed>/ (train_summary.json, preds_val.npz) and a leaderboard_val.csv
# row. Then, for the post-hoc fixes on top of a recipe:
#   python -m src.eval.posthoc --runs e4_deberta_hier_cw_s1 e4_deberta_hier_cw_s2

set -euo pipefail
cd "$(dirname "$0")/.."

configs=("$@")
[ ${#configs[@]} -gt 0 ] || configs=(e4_deberta_hier_cw e4_deberta_hier_subw e4_deberta_hier_ep5)
for c in "${configs[@]}"; do
  [ -f "configs/$c.yaml" ] || { echo "no such config: configs/$c.yaml" >&2; exit 1; }
done
for c in "${configs[@]}"; do
  for seed in 1 2; do
    sbatch --job-name="${c}_s${seed}" --time=03:00:00 scripts/train.sh "configs/$c.yaml" --seed "$seed"
  done
done
squeue --me
