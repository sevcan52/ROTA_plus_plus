`holdout_files.txt` lists the 82 training segments (about 10% of the training split) used for model
selection in all experiments, one graph file name per line as written by `split_holdout.py`.
`scripts/run_gt.sh` moves these files from `data/train` to `data/train_heldout`; `scripts/run_pipeline.sh`
applies the same list to the perception-input graphs.
