# DSAA6000V Steam Game Recommendation

This repository contains the final experiments from the project report on Steam game recommendation under interaction sparsity and strict item cold start. The experiment entry points below match the filenames in the project report and presentation.

## Experiment entry points

| Experiment | Source |
| --- | --- |
| Historical and fresh zero-interaction item cold start | `src/evaluate_frozen_cold_v3.py` |
| Fresh item holdout construction and projection training | `src/run_fresh_cold_v3.py` |
| Full-catalog evaluation at 100%, 40%, 20% and 10% training retention | `src/evaluate_frozen_sparsity_v3.py` |
| Content-kNN, TF-IDF and item-degree routing | `src/teacher_feedback_content.py` |
| Text-field ablations and recommendation exposure | `src/analyze_cold_text_features_v3.py` |
| Warm-only MiniLM transformation and validation | `src/optimize_cold_content_v3.py` |
| Historical projection training and validation helpers | `src/train_personalized_fusion_v2_3_controlled.py`, `src/train_personalized_fusion_v3.py`, `src/evaluate_fusion_v3.py` |

The source directory also includes the relevant preprocessing and archived BPR-MF and LightGCN implementations. The main evaluations read the archived collaborative baselines as they were evaluated for the report.

## Environment

Run the commands from the repository root, using Python 3.9.18 and the versions in `requirements.txt`. The report used PyTorch 2.0.1 with CUDA 11.7. Use a CUDA-enabled build of that version for the projection training scripts and full evaluation with `evaluate_frozen_sparsity_v3.py`. The plot commands and frozen cold evaluations can use CPU. Rebuilding original metadata and MiniLM embeddings separately requires a Parquet reader such as `pyarrow`, a PyTorch-compatible `sentence-transformers` installation, and access to the encoder files.

## Verify the saved results offline

- `experiments/v3/runs/teacher-cold-historical/metrics.csv` and `experiments/v3/runs/teacher-cold-fresh/metrics.csv` contain the cold-start results.
- `experiments/v3/runs/teacher-sparsity/metrics.csv` contains the full-catalog results and item-degree groups. Use rows with `training_item_degree` equal to `all` for the main comparisons.
- `experiments/v3/runs/cold-text-diagnostics/` contains the field ablations and item-level exposure totals used for the figures.

The following commands recreate the two result figures from the included tables. Each plot command expects that its destination PNG does not already exist.

```text
python src/evaluate_frozen_sparsity_v3.py --plot-only --run-id teacher-sparsity
python src/analyze_cold_text_features_v3.py plot --run-id cold-text-diagnostics
```

## Full evaluation inputs

The original data splits, content embeddings, and sparse checkpoints use Git LFS. Run `git lfs pull` to obtain the actual artifacts. `replay_inputs.json` lists the paths and SHA-256 hashes required by each evaluation. Complete checkpoint replay also requires the archived V3 checkpoints and fresh split artifacts from the project workspace. The training commands below can rebuild the fresh split and train a new fresh checkpoint.

```text
python src/evaluate_frozen_cold_v3.py historical --content-baselines --run-id replay-cold-historical
python src/evaluate_frozen_cold_v3.py fresh --content-baselines --run-id replay-cold-fresh
python src/evaluate_frozen_sparsity_v3.py --degree-routing --run-id replay-sparsity
python src/analyze_cold_text_features_v3.py historical --run-id replay-text
python src/analyze_cold_text_features_v3.py fresh --run-id replay-text
python src/analyze_cold_text_features_v3.py plot --run-id replay-text
```

Each evaluation writes a new run directory under `experiments/v3/runs/`. Choose fresh output IDs when repeating evaluations. The text diagnostics use the packaged cold-start metrics as their reference and use the same ID for both partitions and the combined plot.

## Run a new training instance

The following commands use the bundled training settings. If the fresh split directory is absent, `run_fresh_cold_v3.py` rebuilds it from the historical warm interactions and the bundled exclusion list. The new training instance writes its own checkpoints.

```text
python src/train_personalized_fusion_v3.py --run-id rebuild-historical-pilot
python src/train_personalized_fusion_v3.py --resume-run rebuild-historical-pilot --epochs 15 --run-id rebuild-historical-15
python src/run_fresh_cold_v3.py --run-id rebuild-fresh-train
python src/evaluate_frozen_cold_v3.py fresh --content-baselines --fresh-fit-run rebuild-fresh-train --run-id rebuild-cold-eval
```

Exact historical replay uses the archived epoch-15 checkpoint whose SHA-256 is pinned in `frozen_cold_replication.json`. A new training run can produce a different checkpoint. The original preprocessing and baseline training scripts have fixed output paths and should be run in a separate experiment copy if rebuilding those artifacts.
