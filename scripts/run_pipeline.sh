#!/usr/bin/env bash
# Perception-input experiments (Tables 6–9): graph construction from CenterPoint + MCTrack outputs
# with causal kinematics, transfer without adaptation, 20-epoch adaptation per stage, and the
# adaptation / initialization / kinematic-derivation study at the full stage.
#
# Prerequisites: scripts/run_gt.sh has been run (GT-trained checkpoints and the held-out list).
#
# Usage (all four paths are required):
#   META_VAL=/path/to/meta/validation  META_TRAIN=/path/to/meta/training \
#   TRACKS_VAL=/path/to/mctrack_tracks/validation  TRACKS_TRAIN=/path/to/mctrack_tracks/training \
#   bash scripts/run_pipeline.sh
#
# META_* folders contain ts_info/, ego_info/ and gt/; TRACKS_* folders contain vehicle/, pedestrian/
# and cyclist/ (see README.md, "Perception inputs").
# Optional environment variables: DATA_DIR (default ./data), RUNS_DIR (default ./runs)
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

: "${META_VAL:?set META_VAL}" "${META_TRAIN:?set META_TRAIN}" "${TRACKS_VAL:?set TRACKS_VAL}" "${TRACKS_TRAIN:?set TRACKS_TRAIN}"
DATA=${DATA_DIR:-./data}
RUNS=${RUNS_DIR:-./runs}
mkdir -p "$RUNS"
CKPT=$RUNS/gt_main/fut80/seed0/gru/best_heldout.pth                  # GT-trained type-specific model
CKPT_TE=$RUNS/abl_homo_typeemb/fut80/seed0/gru/best_heldout.pth      # GT-trained type-embedded model
HOLDOUT=$DATA/train_heldout/holdout_files.txt
[ -f "$HOLDOUT" ] || HOLDOUT=splits/holdout_files.txt

for d in "$META_VAL" "$META_TRAIN" "$TRACKS_VAL" "$TRACKS_TRAIN"; do
  [ -d "$d" ] || { echo "Directory not found: $d"; exit 1; }
done
for f in "$CKPT" "$HOLDOUT"; do
  [ -f "$f" ] || { echo "File not found: $f (run scripts/run_gt.sh first)"; exit 1; }
done

# 1) graph windows: smoothed (w = 2) and unsmoothed (w = 0) causal kinematics; coverage.csv is
#    written next to the validation graphs
python tracks_to_graphs.py --meta_dir "$META_VAL"   --tracks_dir "$TRACKS_VAL"   --output_dir "$DATA/pipe_val"   --configs gt gtsel gtid full --smooth 2
python tracks_to_graphs.py --meta_dir "$META_TRAIN" --tracks_dir "$TRACKS_TRAIN" --output_dir "$DATA/pipe_train" --configs gt gtsel gtid full --smooth 2
python tracks_to_graphs.py --meta_dir "$META_VAL"   --tracks_dir "$TRACKS_VAL"   --output_dir "$DATA/pipe0_val"   --configs full --smooth 0
python tracks_to_graphs.py --meta_dir "$META_TRAIN" --tracks_dir "$TRACKS_TRAIN" --output_dir "$DATA/pipe0_train" --configs full --smooth 0

# 2) held-out split with the same segments as the GT experiments
split_heldout () {   # $1 = training root, $2 = stage
  mkdir -p "${1}_heldout/$2"
  while read -r f; do
    [ -n "$f" ] || continue
    g="$1/$2/${f%.tfrecord.bin}.bin"
    [ -f "$g" ] && mv "$g" "${1}_heldout/$2/"
  done < "$HOLDOUT"
  echo "$1/$2 held-out: $(ls "${1}_heldout/$2" | wc -l) files"
}
for cfg in gt gtsel gtid full; do split_heldout "$DATA/pipe_train" $cfg; done
split_heldout "$DATA/pipe0_train" full

# 3) coverage statistics (Table 6) and heading diagnostic
python heading_diagnostic.py --meta_dir "$META_VAL" --tracks_dir "$TRACKS_VAL" --coverage "$DATA/pipe_val/coverage.csv" \
  | tee "$RUNS/coverage_heading.txt"

# 4) transfer without adaptation (Table 7; Table 9, rows "No adaptation")
for cfg in gt gtsel gtid full; do
  python train.py --val_dir "$DATA/pipe_val/$cfg" --encoders gru --t_fut 80 --seeds 0 \
    --eval_only --init_from "$CKPT" --out_dir "$RUNS/pipe0_$cfg"
done
python train.py --val_dir "$DATA/pipe0_val/full" --encoders gru --t_fut 80 --seeds 0 \
  --eval_only --init_from "$CKPT" --out_dir "$RUNS/pipe0_full_nosmooth"

# 5) 20-epoch adaptation per stage, three seeds (Table 8)
for cfg in gt gtsel gtid full; do
  python train.py --train_dir "$DATA/pipe_train/$cfg" --heldout_dir "$DATA/pipe_train_heldout/$cfg" \
    --val_dir "$DATA/pipe_val/$cfg" --encoders gru --t_fut 80 --seeds 0 1 2 --epochs 20 \
    --init_from "$CKPT" --out_dir "$RUNS/pipe_ft_$cfg"
done

# 6) full stage: unsmoothed kinematics and random initialization (Table 9)
python train.py --train_dir "$DATA/pipe0_train/full" --heldout_dir "$DATA/pipe0_train_heldout/full" \
  --val_dir "$DATA/pipe0_val/full" --encoders gru --t_fut 80 --seeds 0 1 2 --epochs 20 \
  --init_from "$CKPT" --out_dir "$RUNS/pipe_ft_full_nosmooth"
python train.py --train_dir "$DATA/pipe_train/full" --heldout_dir "$DATA/pipe_train_heldout/full" \
  --val_dir "$DATA/pipe_val/full" --encoders gru --t_fut 80 --seeds 0 1 2 --epochs 20 \
  --out_dir "$RUNS/pipe_scratch_full"

# 7) type-embedded variant at the full stage (Table 9)
if [ -f "$CKPT_TE" ]; then
  TE="--graph_mode homo --type_embedding"
  python train.py --val_dir "$DATA/pipe_val/full" --encoders gru --t_fut 80 --seeds 0 $TE \
    --eval_only --init_from "$CKPT_TE" --out_dir "$RUNS/pipe0_full_typeemb"
  python train.py --train_dir "$DATA/pipe_train/full" --heldout_dir "$DATA/pipe_train_heldout/full" \
    --val_dir "$DATA/pipe_val/full" --encoders gru --t_fut 80 --seeds 0 1 2 --epochs 20 $TE \
    --init_from "$CKPT_TE" --out_dir "$RUNS/pipe_ft_full_typeemb"
else
  echo "Type-embedded checkpoint not found ($CKPT_TE); step 7 skipped."
fi

# 8) constant-velocity baseline on every stage (Tables 8 and 9)
python cv_baseline.py --dirs "$DATA/pipe_val/gt" "$DATA/pipe_val/gtsel" "$DATA/pipe_val/gtid" "$DATA/pipe_val/full" \
  --t_fut 80 --out "$RUNS/cv_baseline_pipeline.csv"

echo "Done. If a multi-seed run was interrupted, merge per-seed summaries with merge_seeds.py."
