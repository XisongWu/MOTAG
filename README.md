# MOTAG

MOTAG: A multi-omics text-augmented graph neural network for cancer driver gene prediction.

## Data and software

- [Training data (v1)](https://doi.org/10.5281/zenodo.25683578) — six networks, gene embeddings and masks, multi-omics features, 15 cancer-specific tasks and five-fold partitions.
- [Aggregate results](https://doi.org/10.5281/zenodo.25676146) — summary tables, selected figure source data and fold-level metrics.
- [Software archive (v1.0.0-rc.1)](https://doi.org/10.5281/zenodo.25675358) — the Python scripts and configurations match the [v1.0.0 release](https://github.com/XisongWu/MOTAG/releases/tag/v1.0.0).

## Using the training data

Download MOTAG_training_v1.zip and SHA256SUMS.txt from the training data record. Verify the checksum and extract the archive inside the [MOTAG software directory](MOTAG/) alongside tools/ and motag/. Follow MOTAG_training_v1/README.md for loading instructions and PROVENANCE.md for source information. Review the original providers' terms before redistributing third-party material.

From the software directory, check the fixed partitions with:

```sh
python tools/check_splits.py MOTAG_training_v1/splits
```

Use augmented_h5 for pan-cancer inputs and cancer for the 15 cancer-specific analyses. See the [software instructions](MOTAG/README.md) for environment setup.
