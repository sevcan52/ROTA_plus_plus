# ROTA++

Ego-aware, agent-centric trajectory prediction on heterogeneous traffic graphs, evaluated with ground-truth (GT) inputs and at the end of a cascaded LiDAR pipeline (CenterPoint → MCTrack → graph construction → ROTA++) on the Waymo Open Perception Dataset (WOPD).

This repository accompanies the paper *"ROTA++: Ego-Aware, Agent-Centric Trajectory Prediction on Heterogeneous Graphs with a Controlled Analysis of the Perception–Prediction Gap from Raw LiDAR"*.

![ROTA++ pipeline](docs/figure1_pipeline.png)

## Repository layout

| File | Purpose |
|---|---|
| `waymo_to_graphs.py` | WOPD tfrecords → heterogeneous graph windows with GT inputs (annotated kinematics) |
| `tracks_to_graphs.py` | CenterPoint + MCTrack outputs → graph windows for the four evaluation stages (GT, GT-sel, GT-id, Full) with causal, position-derived kinematics; writes per-segment coverage statistics |
| `split_holdout.py` | Stratified, segment-level held-out subset of the training split (model selection) |
| `hetero_layers.py` | Heterogeneous message-passing wrappers |
| `model.py` | ROTA++ predictor (`--graph_mode hetero\|shared\|homo`, `--type_embedding`) |
| `train.py` | Training and evaluation; GRU, LSTM and Conv1D encoders trained under identical batch order; multi-seed summaries |
| `merge_seeds.py` | Merges per-seed summaries into mean ± std |
| `cv_baseline.py` | Constant-velocity baseline evaluated on the same graphs and metrics |
| `heading_diagnostic.py` | Coverage summary (Table 6) from `coverage.csv` and the heading-agreement diagnostic of matched GT–track pairs |
| `test_causality.py` | Leakage test: perturbs everything after the anchor frame and checks that all model inputs are unchanged |
| `smoke_test.py` | End-to-end check on synthetic graphs (no WOPD required) |
| `scripts/run_gt.sh` | GT-input experiments (Tables 4 and 5) |
| `scripts/run_ablations.sh` | Component and heterogeneity ablations (Table 5) |
| `scripts/run_pipeline.sh` | Perception-input experiments (Tables 6–9) |
| `splits/holdout_files.txt` | The 82 training segments used for model selection |

All scripts are run from the repository root; data and results are written to `./data` and `./runs` unless `DATA_DIR` / `RUNS_DIR` are set.

## Requirements

* Python ≥ 3.9, PyTorch, DGL, NumPy (`pip install -r requirements.txt`)
* For `waymo_to_graphs.py` only: TensorFlow and the `waymo-open-dataset` package matching WOPD v1.4.x
* For the perception-input experiments: detections from [CenterPoint](https://github.com/tianweiy/CenterPoint) and tracklets from [MCTrack](https://github.com/megvii-research/MCTrack), both used through their original implementations without modification

Quick check after installation:

```bash
python smoke_test.py
```

## Data

The experiments use WOPD v1.4.2 (773 training and 202 validation segments; 771 training segments yield at least one graph window). The dataset is available at <https://waymo.com/open/> under its own license and is not redistributed here.

### Graph schema

* Node types: `0` ego, `1` vehicle, `2` pedestrian, `4` cyclist. The ego node only sends messages and is never predicted.
* Twelve relations `e{src}{dst}` from every source type to every target type (vehicle, pedestrian, cyclist), fully connected within 50 m of the ego vehicle.
* Windows anchored at the current frame: 1 s observation (10 frames), 5 s / 8 s prediction (50 / 80 frames) at 10 Hz.
* Node features `x, y, vx, vy, cos θ, sin θ, ax, ay` (global frame) with explicit observation and future validity masks.

### Perception inputs

`tracks_to_graphs.py` expects two folders per split. Files are matched by segment name.

```
<meta_dir>/
  ts_info/ts_<segment>.json      frame timestamps (µs)
  ego_info/ego_<segment>.npz     ego_infos (T, 1, 16): [f, 0, 0] = ego-to-global 4×4 pose
  gt/gt_<segment>.npz            bboxes[f][k] = [x, y, z, yaw, l, w, h] (global); ids (GT string ids); types (1/2/4)
<tracks_dir>/
  vehicle/vehicle_<segment>.npz
  pedestrian/pedestrian_<segment>.npz
  cyclist/cyclist_<segment>.npz  ids[f] = track ids; bboxes[f][k] = [x, y, z, yaw, w, l, h, score] (global)
```

Track yaw follows the nuScenes convention (Waymo heading = yaw + π/2). In the paper, CenterPoint was run with a score threshold of 0.1 and MCTrack with an input threshold of 0.5.

## Reproducing the experiments

```bash
# GT inputs: graph generation, held-out split, encoder comparison, ablations, CV baseline
bash scripts/run_gt.sh /path/to/waymo/training /path/to/waymo/validation 8

# Perception inputs (requires the GT-trained checkpoints from the previous step)
META_VAL=/path/to/meta/validation      META_TRAIN=/path/to/meta/training \
TRACKS_VAL=/path/to/mctrack_tracks/validation  TRACKS_TRAIN=/path/to/mctrack_tracks/training \
bash scripts/run_pipeline.sh
```

| Paper | Output |
|---|---|
| Table 4 | `runs/gt_main/fut{50,80}/summary_seeds.csv`, `runs/cv_baseline_gt.csv` |
| Table 5 | `runs/gt_main/fut80` (reference) and `runs/abl_*/fut80/summary_seeds.csv` |
| Table 6 | `runs/coverage_heading.txt` (from `data/pipe_val/coverage.csv`) |
| Table 7 | `runs/pipe0_{gt,gtsel,gtid,full}/fut80/seed0/summary.csv` |
| Table 8 | `runs/pipe_ft_{gt,gtsel,gtid,full}/fut80/summary_seeds.csv`, `runs/cv_baseline_pipeline.csv` |
| Table 9 | `runs/pipe0_full*`, `runs/pipe_ft_full*`, `runs/pipe_scratch_full` |

Each output directory contains `config.txt`, per-seed and per-encoder `log.csv`, the selected checkpoints and summary files with validation ADE/FDE (overall and per class). The leakage test can be run on any segment:

```bash
python test_causality.py --meta_dir /path/to/meta/validation --tracks_dir /path/to/mctrack_tracks/validation
```

## Evaluation protocol

* Step-masked ADE/FDE: agents need not remain visible over the whole horizon; one trajectory per agent (K = 1).
* Model selection on the held-out training segments in `splits/holdout_files.txt`; all reported numbers are computed on the full 202-segment validation split.
* Three seeds (0, 1, 2) with identical batch order across encoders within a seed.
* Perception-input kinematics are derived causally from the observed positions of each window (moving average with half-window 2, then finite differences); labels are assigned only through the GT match at the anchor frame.

## Citation

If you use this code, please cite the paper (the full reference will be added upon publication).
