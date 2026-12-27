# Experiment plans v0.4.0

Use run_experiments.py with the locked Python interpreter. With no arguments it prints the unique MOTAG jobs. Supplying --suite filters the plan. No training starts unless --execute is present. The baseline suite only displays reference specifications. No external script is imported or launched.

| Suite | Five-fold jobs | Design |
|---|---:|---|
| reference | 21 | Six pan-cancer networks and 15 fixed cancer-specific CPDB tasks |
| modality | 12 | Four CPDB conditions at seeds 42, 2026, 3407 |
| ablation | 18 | Full reference and eight single changes on CPDB and STRINGdb |
| factorial | 24 | Both networks, three seeds and four node/edge combinations |
| permutation | 22 | Both networks with actual text plus ten permutations each |
| sensitivity | 24 | Six networks with 2, 4, 8 and 16 cancer channels per view |
| scope | 60 | Two networks by 15 cancers with target-only or pan-cancer features |

The union has 163 distinct jobs. Full-width and seed-42 references are shared. Run individual suites into separate fresh roots or select unique IDs with --job. An existing job directory stops execution to prevent overwrites.

Example arguments for the project interpreter followed by run_experiments.py:

```text
--suite factorial
--job pan_cancer-CPDB-s42-perm1001
--suite sensitivity --data-root INPUT --output NEW_RESULTS --device cuda:0 --execute
--suite sensitivity --summarize NEW_RESULTS --output NEW_REPORT
--job pan_cancer-CPDB-s42-k2 --data-root INPUT --checkpoint TRUSTED_BEST_PT --output NEW_PREDICTIONS --execute
```

INPUT is external. Place the folders in data_lock.md at augmented_h5, cancer, EMOGI and controls/data/text (with controls/data/graphs alongside). For scope, mount the historical H5 directories at scope/target3 and scope/pan48. Each contains CPDB and STRINGdb subdirectories with CANCER_with_text.h5 files. Preserve external HDF5 link targets. Scope retains hidden size 128, its own labels and validation AP. The Table 2 profile uses hidden size 48, a binary CPDB graph and validation AUPRC.

F means both pathways, N node only, E edge only, B both disabled. The factorial interaction is F − N − E + B. Permutations move the first three text blocks and availability flags together for all nodes once per seed, keeping model seed 42. Channels are ranked by NCG 7.2 coding positives only for feature selection. Within each block selected columns retain source order. Reweight each network equally for sensitivity. Contrast outputs use raw AUPRC fractions. Multiply differences by 100 for percentage points. The summary command uses saved fold predictions and requires all jobs in the selected suite.

## External baselines

baselines.json gives candidate entry names, fingerprints, arguments and task scope. The additional local review plan expands explicit and internal CV separately. Placeholders require a compatible external project layout. No third-party model sources are bundled for public redistribution. Confirm upstream licenses, original environment, data versions, split order, cache versions and executed commit before release.

MTGCN and SGCD need the network-aware variants for Table 1. HGDC needs its auxiliary graph module. Pan-cancer MODIG uses multiple graph views, whereas the Table 2 results labeled MODIG_PPI use only PPI. DRIVE and deepCDG retain separate upstream protocols. In particular, the Table 1 native-network deepCDG run monitors training loss. Do not apply MOTAG checkpoint selection to the external models.
