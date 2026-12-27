# Reproducibility audit

A source-only copy was tested with the existing Windows reference interpreter. External files were explicitly provided to the data and paper checks.

| Check | Observed result |
|---|---|
| Model, data, training, experiments and analysis | All 52 historical lock entries matched |
| CPU tests | Five test scripts passed, including 14 model configurations and checkpoint round trips, data contracts, 163 planned jobs and analysis checks |
| CLI parsing | Training, analysis, experiment planning, text rebuilding and paper rendering accepted --help |
| Annotation pipeline | The offline preflight accepted the annotation and encoder hashes and found six original H5 files |
| Augmented data | All six historical H5 hashes matched |
| Splits | 110 archived folds passed range, disjointness and test coverage checks. Loading real inputs reproduced all 110 ordered partitions across 22 datasets, including the fixed cancer splits |
| Manuscript | All 189 intermediate file hashes matched. Fifteen CSV tables matched submission cells. Eleven PNGs matched exactly. Four differed within the figure number region only and matched SVG text. Fig2 matched the known redraw with a different layout. Fig1 is a reference copy |

The paper check uses intermediate results. It preserves 17 manuscript-only cells, including macro averages and driver percentages. It does not independently validate those cells, Word formatting or every figure annotation. See paper/index.csv for scope. Pixel comparisons depend on the renderer and fonts.

## Limits

The environment reported two Matplotlib metadata versions (3.7.0 and 3.7.5). The imported module reported 3.7.0. Dependency checks reported missing rdflib for torch-geometric and xmltodict for bioservices. The latter package is outside the direct project dependencies. These issues did not prevent the tested routes. Resolve declared dependencies and rerun the audit when installing separately.

This audit did not reinstall the environment, re-encode the entire text corpus, retrain models, rerun third-party baselines or reacquire controlled datasets. An independently downloadable data bundle and full end-to-end replication remain outstanding.
