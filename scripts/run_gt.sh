#!/usr/bin/env bash
# GT-input experiments: graph generation, held-out split, main encoder comparison (Table 4)
# and the component / heterogeneity ablations (Table 5).
#
# Usage:
#   bash scripts/run_gt.sh /path/to/waymo/training /path/to/waymo/validation [WORKERS]
#
# Optional environment variables:
#   DATA_DIR  graph output root      (default: ./data)
#   RUNS_DIR  experiment output root (default: ./runs)
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

TRAIN_TF=${1:?"usage: bash scripts/run_gt.sh <waymo training tfrecords> <waymo validation tfrecords> [workers]"}
VAL_TF=${2:?"usage: bash scripts/run_gt.sh <waymo training tfrecords> <waymo validation tfrecords> [workers]"}
WORKERS=${3:-8}
DATA=${DATA_DIR:-./data}
RUNS=${RUNS_DIR:-./runs}
mkdir -p "$RUNS"

for d in "$TRAIN_TF" "$VAL_TF"; do
  [ -d "$d" ] || { echo "Directory not found: $d"; exit 1; }
done

# 0) sanity check on synthetic data
python smoke_test.py

# 1) graph windows from the WOPD tfrecords (existing .bin files are skipped)
python waymo_to_graphs.py --input_dir "$TRAIN_TF" --output_dir "$DATA/train" --workers "$WORKERS"
python waymo_to_graphs.py --input_dir "$VAL_TF"   --output_dir "$DATA/val"   --workers "$WORKERS"

# 2) held-out subset of the training split used for model selection.
#    The list used in the paper is shipped in splits/holdout_files.txt; if it is absent,
#    a stratified split is drawn with split_holdout.py (seed 0).
if [ ! -f "$DATA/train_heldout/holdout_files.txt" ]; then
  if [ -s splits/holdout_files.txt ]; then
    mkdir -p "$DATA/train_heldout"
    while read -r f; do
      [ -n "$f" ] || continue
      [ -f "$DATA/train/$f" ] && mv "$DATA/train/$f" "$DATA/train_heldout/"
    done < splits/holdout_files.txt
    cp splits/holdout_files.txt "$DATA/train_heldout/holdout_files.txt"
  else
    python split_holdout.py --src "$DATA/train" --dst "$DATA/train_heldout" --frac 0.1 --seed 0
  fi
fi
echo "held-out segments: $(ls "$DATA/train_heldout" | grep -c '\.bin$')"

# 3) main experiment: three temporal encoders, 5 s and 8 s horizons, three seeds (Table 4)
python train.py --train_dir "$DATA/train" --heldout_dir "$DATA/train_heldout" --val_dir "$DATA/val" \
  --epochs 60 --encoders gru lstm conv1d --t_fut 50 80 --seeds 0 1 2 --out_dir "$RUNS/gt_main"

# 4) ablations (Table 5)
DATA_DIR="$DATA" RUNS_DIR="$RUNS" bash scripts/run_ablations.sh

# 5) constant-velocity baseline on the GT graphs (Table 4)
python cv_baseline.py --dirs "$DATA/val" --t_fut 50 80 --out "$RUNS/cv_baseline_gt.csv"

echo "Done. Summaries: $RUNS/*/fut*/summary_seeds.csv"
