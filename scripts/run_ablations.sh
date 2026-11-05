#!/usr/bin/env bash
# Component and heterogeneity ablations (GRU, 8 s, three seeds; Table 5).
# Reference configuration: $RUNS_DIR/gt_main/fut80 (graph_mode = hetero).
# Ablations whose summary already exists are skipped.
#
# Usage: bash scripts/run_ablations.sh
# Optional environment variables: DATA_DIR (default ./data), RUNS_DIR (default ./runs)
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

DATA=${DATA_DIR:-./data}
RUNS=${RUNS_DIR:-./runs}
COMMON="--train_dir $DATA/train --heldout_dir $DATA/train_heldout --val_dir $DATA/val --epochs 60 --encoders gru --t_fut 80 --seeds 0 1 2"

run () {   # run <output folder> <flags...>
  local out=$1; shift
  if [ -f "$RUNS/$out/fut80/summary_seeds.csv" ]; then echo "skipped (exists): $out"; return; fi
  python train.py $COMMON "$@" --out_dir "$RUNS/$out"
}

# component ablations
run abl_no_ego          --no_ego
run abl_no_agent_frame  --no_agent_frame
run abl_fusion_sum      --fusion sum
# heterogeneity study
run abl_shared          --graph_mode shared                      # shared weights, relation-wise aggregation
run abl_homo            --graph_mode homo                        # fully homogeneous message passing
run abl_homo_typeemb    --graph_mode homo --type_embedding       # shared weights + learned type embeddings
echo "Ablations finished."
