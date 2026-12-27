# Analysis workflows v0.6.0

Use run_analysis.py --config INPUTS.json --output NEW_DIRECTORY with the project interpreter. Only include input groups being analyzed. Paths are relative to the JSON file. No network access is required.

| Inputs | Calculation |
|---|---|
| shap | Rebuild S9 and S10 from NETWORK_top20_seedSEED/GENE_shap.json for CPDB and STRINGdb at 42, 43, 44. |
| perturbations and review with shap | Pair mask and deletion by span. Join approved CPDB phrases to fully containing units. |
| scores and cgc | Read six NETWORK_fivefold_scores.csv files and a census CSV with Gene Symbol. Remove all benchmark labels across networks and CGC before ranking. |
| rankings | Intersect top 100 in ranking_seedSEED_NETWORK_F.csv.gz across CPDB and STRINGdb at 42, 2026 and 3407. |
| intogen and bailey | Rebuild S11 from the two model_hits.csv tables using F minus B. |
| cells | Recalculate paired log2 CPM ratios and patient group means from stage3_single_cell_patient_effects.csv.gz. |
| pathways, depmap, gdsc | Recalculate BH adjustments from saved test tables. Use joint pathway correction and only testable DepMap pairs. |
| ctd | Recalculate upper-tail hypergeometric tests and within-group/database BH corrections. |

For example, a minimal JSON object is {"shap":"inputs/shap"}. The full evidence workflow requires external data and reviewed annotations. This command does not download sources, screen papers, create cell annotations or refit drug models.

## Text inference

Use interpretation/run_shap.py or interpretation/run_perturbation.py with --config and --network. Supply absolute paths in a copy of interpretation/example.json. The encoding root must contain prepared, embeddings and augmented_h5. The fold directory must contain trusted best.pt, splits.npz and test_predictions.csv. Default execution checks input metadata. Explicit inference adds --run, repeated --gene options for test genes and --output for a new directory. Run each permutation seed separately. For Shapley analysis require NETWORK_phrase_review.csv with approved offsets. Perturbations need the reviewed spans for exact unit replication. Masking all approved spans is the Shapley reference. Unreviewed automatic segmentation can change the unit set.

The category_effects function in interpretation/effects.py evaluates global removal of each of the three active categories. Supply an evaluation model, the graph and held-out node indices. The function returns full scores and full minus ablated probabilities. Patient IDs, local paths, review text and licensed input files must be reviewed before distribution.
