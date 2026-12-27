# Data access and versioning

No external archive is bundled with this code. Paths below are caller supplied. Preserve the original file names, row order, network identifiers and split ordering. A SHA-256 digest identifies a snapshot and cannot replace access to it.

| Artifact | Provenance and matching information | Proposed distribution |
|---|---|---|
| Six original networks with multi-omics and labels | manifests/original_networks.csv, NETWORK_multiomics.h5 | Obtain the historical benchmark from its provider. Confirm origin, version and permissions before sharing any copy. |
| Six augmented networks | preprocessing/data_versions.json, NETWORK_with_text.h5 | Rebuild locally or obtain an approved snapshot. Check links as well as file bytes. |
| NCBI gene summaries, UniProt, GO and GOA | Four source names and layout in data_lock.md | Obtain matching snapshots from providers. Retain original records outside Git. |
| PubMedBERT | microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext at e1354b7a3a09615f6aba48dfad4b7a613eef7062 | Obtain the encoder separately. Verify the local files with preprocessing/rebuild_text.py --check-only and the required path arguments. |
| Five-fold partitions | manifests/datasets.csv and manifests/splits.csv | Publish ordered fingerprints. Release index arrays separately only after checking their terms and node mapping. |
| Cancer-specific and modality experiments | CPDB_15cancer_unified, aligned text and EMOGI_CPDB | Separate external inputs. Do not substitute the pan-cancer node order or use newly randomized splits. |
| External baselines | experiments/baselines.json | Descriptors only. Confirm exact code revisions and licenses with the relevant providers. |
| Biological evidence | analysis.md and run_analysis.py | Obtain authorized snapshots of catalogues, expression, dependency and drug evidence. Exclude identifiers and manual review text from the source release. |
| Paper intermediates | paper/lock.json | Separate review required for the reference PDF, SHAP records, patient data and derived catalogue tables. No public download is configured. |

## Verification

Set variables to the corresponding directories and run from the repository root.

~~~powershell
& $py -B ./tools/audit.py --original-networks $original --augmented-h5 $h5 --paper-inputs $inputs
& $py -B ./tools/check_splits.py $splits
& $py -B ./tools/check_networks.py $h5 --cancer $cancer --mapping $mapping --emogi $emogi --text $text
~~~

The split folder contains one directory per dataset and fold_01.npz through fold_05.npz. Each train, val and test array is hashed in order as little-endian signed 64-bit integers. The network checker regenerates the six pan-cancer partitions and optionally the modality partitions. It reads the fixed partitions for 15 cancers. This tests index identity independently of NPZ compression. Historical files can have distinct hashes after re-export even when array values match.

For a reviewed data release, record the source identifier, access conditions, version, retrieval date, transformation, checksum and corresponding code tag per asset. Archive only cleared artifacts. Supply acquisition instructions for all remaining dependencies. Before citing any DOI, test retrieval in a separate installation and verify the rebuilt outputs.

