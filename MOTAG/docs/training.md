# MOTAG training and evaluation v0.3.0

Invoke run_motag.py with the project interpreter. The following lines give arguments only. Replace capitalized paths with local paths. Supply a new output directory outside the source tree for every command.

```text
train --profile pan_cancer --dataset CPDB --data AUGMENTED_H5 --output NEW_RUN
predict --profile pan_cancer --dataset CPDB --data AUGMENTED_H5 --checkpoint NEW_RUN/fold_01/best.pt --output NEW_INFERENCE
evaluate --runs NEW_RUN --output NEW_REPORT
evaluate --runs RUN42 RUN2026 RUN3407 --table3 --output NEW_SEED_REPORT
```

Model commands accept --device cuda:0 or cpu. GPU most closely matches the historical experiment. See data_lock.md and model_lock.md for file layouts and profile names.

- Tables 1 and 4 use pan_cancer or ablation_* with a network ID and the augmented H5 directory.
- Table 2 uses cancer_specific and a cancer code as --dataset. Supply the parent of CPDB_15cancer_unified and text_aligned.npz as --data and optionally --mapping for text_alignment.csv.
- Table 3 uses cpdb_omics_only, cpdb_text_only, cpdb_concat or cpdb_edge_off with --dataset CPDB, --data pointing to the EMOGI CSV root and --text-dir to the paired text cache. Use --seed 42, 2026 and 3407 separately for each condition.

Training fits five models using the fixed splits. Initialization uses the base seed (default 42) plus the zero-based fold. Full-graph learning uses unweighted BCE with logits on training nodes only, Adam at 0.001 and weight decay 0.0001. Select by validation AP except Table 2 which uses trapezoidal AUPRC. Strict improvement resets patience. Stop at 50 stale epochs or 500 total. Reload the selected checkpoint before testing.

Each fold stores best.pt, splits.npz, history.json, metrics.json and test_predictions.csv. The run includes config.json, fold_metrics.csv and summary.json. Weights support inference only. Optimizer state is not saved. Load trusted checkpoints only. Legacy state and state_dict keys work, but legacy files without metadata need independent profile and dataset checks.

Prediction writes all-node sigmoid scores for one checkpoint. Use only held-out predictions for evaluation. Evaluation reads five fold directories, optionally under artifacts, and reports runs.csv and summaries.json. Report trapezoidal AUPRC separately from AP. F1 and accuracy use a threshold of 0.5 inclusive. Sample SD uses ddof=1. With --table3, supply three runs for one condition. The program checks matched test genes and labels and writes seed_summary.json using five-fold means followed by across-seed statistics. Remove local paths from reports before publishing.
