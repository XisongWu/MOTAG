# Data lock v0.2.0

Use the model profiles in model_lock.md. Model parameters have not changed. The following paths are supplied by the caller. Data files are external and are not included in this source snapshot.

## Tables 1 and 4

```python
from motag.data import load_data, make_splits
data = load_data(augmented_h5_directory, "CPDB")
folds = make_splits(data)
```

Supported IDs are CPDB, IREF_2015, IREF, MULTINET, PCNET and STRINGdb. Read the six *_with_text.h5 files. Retain the first 48 columns in mutation, methylation, expression order (16 channels each). Drop CNV. Use the weighted adjacency in transposed sparse form. Use the union of the original label masks for stratified five-fold CV, outer seed 42, inner validation fraction 0.2 and random state 42 plus the zero-based fold number. Outside the masks a zero in y is a placeholder. Never train on those nodes.

## Table 3

Run preprocessing/controls.py with --h5 pointing to the augmented H5 directory, --csv to the parent of EMOGI_CPDB, and --output to a fresh working directory. Retain the data/text and data/graphs folders together. The adapter checks CSV and graph hashes.

```python
from motag.emogi import load_data as controls
control = controls(csv_root, "CPDB", text_dir=work_dir / "data/text")
control_folds = make_splits(control)
```

Use the same splits for all three training seeds. Preserve duplicate source rows and their order.

## Table 2

Place CPDB_15cancer_unified, text_alignment.csv and text_aligned.npz together under base. The unified package is an external input. Its common/gene_index.tsv defines a separate node order. To reconstruct text_aligned.npz on a new path, use the historical alignment CSV.

```python
from motag.cancer import align_text, load_cancer
# Only when the aligned file is absent
# align_text(base/"CPDB_15cancer_unified", cpdb_h5, base/"text_alignment.csv", base/"text_aligned.npz")
cancer_data, fixed_folds = load_cancer(base, "BLCA")
```

Use the returned fixed partitions. Do not call make_splits on cancer_data. Inputs are the standardized MF, METH and GE columns for that cancer, the binary adjacency and ternary labels (-1 unlabeled). Each split is a tuple of zero-based train, validation and test arrays.

## Annotation rebuild

Run preprocessing/rebuild_text.py with --root pointing to the parent of raw, --networks pointing to the six *_multiomics.h5 files, --encoder pointing to the local PubMedBERT snapshot and --output pointing to a new directory. Add --check-only for source and encoder checks without encoding. The root contains raw/ncbi/human_gene_reports.jsonl.gz, raw/uniprot/human_all_uniprot.tsv, raw/go/HUMAN-uniprot.gaf.gz and raw/go/go-basic.obo.

The pipeline builds gene records, aligns the union, applies sentence-level cancer_driver filtering and own-gene masking, realigns and encodes five slots. Only NCBI summary, GO BP and GO MF contribute to paper profiles. Missing channels are masked. Use 512-token nonoverlapping windows, content-token weighted pooling and final L2 normalization. See preprocessing/data_versions.json for encoder revision, hashes and package versions. Source hashes identify historical files. Rebuilt metadata may contain different paths and timestamps.

Run tests/test_data.py for a synthetic CPU test. No training is required. Upstream benchmark construction and raw database acquisition are outside this snapshot. Redistribution rights must be checked separately.
