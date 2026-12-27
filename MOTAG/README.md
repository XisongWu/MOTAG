# MOTAG

Multi-omics text-augmented graph neural network for cancer driver gene prediction.

This source candidate contains model definitions, preprocessing, five-fold training and evaluation, intervention plans, biological analyses and plotting scripts. It excludes private archives, third-party implementations, pretrained weights and experiment data. No public dataset release or paper DOI is claimed.

## Start here

Use the repository root for the following PowerShell examples. Set $py to the absolute path of the reference Python interpreter. Use a fresh output directory for each command. No training or network access is needed for these checks.

~~~powershell
& $py -B ./tools/audit.py --tests
& $py -B ./run_experiments.py --suite reference
~~~

The audit checks the historical module locks, paper code and CPU tests. The reference suite prints a plan. The complete design has 163 distinct MOTAG jobs across seven overlapping suites. See [the experiment guide](docs/experiments.md) for baselines, seeds and execution.

## Environment

The tested Windows interpreter used Python 3.8.15, PyTorch 1.8.0 with CUDA 11.1, PyG 2.0.1 and Matplotlib 3.7.0. For a separate installation, create the base with `conda env create -f environment.yml` and activate motag-reference. Install torch-scatter, torch-sparse, torch-cluster and torch-spline-conv builds matching the Python, PyTorch and CUDA ABI listed in requirements.txt. Then use the new environment's interpreter.

~~~powershell
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -B ./tools/audit.py --tests
~~~

The YAML is a base specification. The requirements file pins observed project packages. Neither is a fully resolved portable environment. Fresh installation and GPU training parity remain unverified. See [audit scope](docs/reproducibility.md) for dependency issues. The local reference environment should be left unchanged.

## Reproduction routes

| Goal | Instructions | Required inputs |
|---|---|---|
| Understand the model | [Profiles](docs/model_lock.md) | Synthetic tensors for tests |
| Prepare text and graphs | [Data contract](docs/data_lock.md) | Historical graphs, annotations and encoder |
| Train, predict or evaluate | [Training](docs/training.md) | Task-specific data or trusted checkpoints |
| Rebuild biological results | [Analysis](docs/analysis.md) | Reviewed annotations and evidence inputs |
| Rebuild figures and tables | [Paper guide](paper/README.md) and [index](paper/index.csv) | Complete intermediate input bundle |
| Verify provenance | [Data access](docs/data_access.md) | Matching local files |

For one CPDB training run, set $h5 to the directory containing the six augmented H5 files and $run to a new destination outside the repository. This command starts five-fold training.

~~~powershell
& $py -B ./run_motag.py train --profile pan_cancer --dataset CPDB --data $h5 --output $run
~~~

Checkpoints must come from a trusted source. No open-source license has been selected for this candidate. Third-party data, code, model and figure rights remain with their respective holders.
