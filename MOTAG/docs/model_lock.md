# MOTAG model lock v0.1.0

This extraction covers model construction and forward inference for Tables 1–4. Training, data preparation and third-party baselines remain outside this release.

```python
from motag import build_model, profiles
model = build_model("pan_cancer").eval()
print(list(profiles()))
# logits, knowledge, omics = model(data)
```

Use the factory. The historical Net defaults include four omics and do not describe the pan-cancer model. Profiles are stored in motag/profiles.json. Use the exact names listed there.

| Table | Profile | Omics width per view | Hidden | Semantic edges | Validation selection |
|---|---|---:|---:|---|---|
| 1 | pan_cancer | 16 | 128 | on | AP |
| 2 | cancer_specific | 1 | 48 | on | trapezoidal AUPRC |
| 3 | cpdb_edge_off | 16 | 128 | off | AP |
| 3 | cpdb_concat, cpdb_text_only, cpdb_omics_only | 16 | 128 | off | AP |
| 4 | pan_cancer and eight ablation_* profiles | 16 | 128 | variant dependent | AP |

All profiles use a 64-unit classifier and dropout 0.3. Table 3 controls use a separate Control class. The historical condition called full in Table 3 has semantic edge reweighting disabled. Table 4 uses its own paired reference.

## Inputs

Use an object with x (float32, N by 3 times the view width, mutation then methylation then expression), adj (weighted torch_sparse.SparseTensor with destination rows and source columns), text (float32, N by 5 by 768), and text_mask (boolean, N by 5). The slots are NCBI summary, GO BP, GO MF, GO CC and UniProt mechanism. Only the first three contribute. Table 2 uses a binary graph. Preserve node order and original adjacency preprocessing. Output zero is a vector of logits. Apply sigmoid for probabilities.

## Verification

Run tests/test_models.py with the project interpreter. The test uses only synthetic tensors. The reference environment uses Python 3.8.15, torch 1.8.0, PyG 2.0.1 and compatible torch_sparse. Model weights are external. Historical checkpoint keys are state for Table 2 and state_dict for the other tables. Load only trusted checkpoints.

The extracted model.py matches the Table 1/4 snapshot byte for byte. Its optional edge activation checkpointing branch is disabled for Tables 2 and 3. The older source used there lacks this branch. Inference parity checks do not establish training equivalence. Version fingerprints are in MODEL_LOCK.sha256, relative to the project root.
