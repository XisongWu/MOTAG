"""One full-graph training protocol, with table-specific validation selection."""
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from . import build_model, profiles
from .evaluation import EarlyStop, metrics, save_json, selection, summarize, write_rows


def seed_fold(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def inputs(data):
    # The model never receives labels or split metadata.
    return SimpleNamespace(x=data.x, adj=data.adj, text=data.text, text_mask=data.text_mask)


def identity(data, profile, dataset):
    return dict(profile=profile, dataset=dataset, model=profiles()[profile],
                nodes_sha256=hashlib.sha256(json.dumps(list(data.names)).encode()).hexdigest())


def checkpoint(path, model, meta, epoch, value):
    tmp = path.with_suffix('.tmp')
    torch.save(dict(state_dict=model.state_dict(), metadata=meta, epoch=epoch,
                    selection=selection(meta['profile']), validation_score=value), str(tmp))
    tmp.replace(path)


def restore(path, model, meta):
    # PyTorch 1.8 deserializes pickle. Only load trusted local checkpoints.
    state = torch.load(str(path), map_location='cpu')
    if 'metadata' in state and any(state['metadata'].get(k) != v for k,v in meta.items()):
        raise ValueError('Checkpoint metadata does not match model or dataset')
    if 'experiment' in state.get('metadata', {}) and 'experiment' not in meta:
        raise ValueError('Use the matching experiment job for prediction')
    model.load_state_dict(state.get('state_dict', state.get('state')), strict=True)
    return int(state['epoch'])


@torch.no_grad()
def predict(model, data):
    model.eval()
    scores = model(inputs(data))[0].sigmoid().cpu().numpy()
    if scores.shape != (len(data.names),) or not np.isfinite(scores).all():
        raise ValueError('Unexpected node scores')
    return scores


def export_predictions(path, data, scores, indices=None):
    rows = []
    for i in (range(len(scores)) if indices is None else indices):
        row = dict(node_index=int(i), gene=data.names[i], probability=float(scores[i]))
        if indices is not None:
            row['label'] = int(data.y[int(i)].item())
        rows.append(row)
    write_rows(path, rows)


def train_fold(data, split, folder, meta, factory=build_model):
    train, val, test = split
    device = data.x.device
    folder.mkdir()
    np.savez(folder/'splits.npz', train=train, val=val, test=test)
    seed_fold(meta['seed'])
    model = factory(meta['profile']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    ids = torch.as_tensor(train, dtype=torch.long, device=device)
    target = data.y[ids].float()
    validation = data.y[torch.as_tensor(val, device=device, dtype=torch.long)].cpu().numpy()
    graph = inputs(data)
    key = selection(meta['profile'])
    stop, history = EarlyStop(50), []
    for epoch in range(1, 501):
        model.train()
        optimizer.zero_grad()
        logits = model(graph)[0]
        loss = binary_cross_entropy_with_logits(logits[ids], target)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        loss.backward()
        if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise FloatingPointError('Nonfinite gradient')
        optimizer.step()
        values = metrics(validation, predict(model, data)[val])
        history.append(dict(epoch=epoch, loss=float(loss.detach()), validation=values))
        if stop.update(epoch, values[key]):
            checkpoint(folder/'best.pt', model, meta, epoch, stop.best)
        if stop.stopped:
            break
    save_json(folder/'history.json', history)
    if restore(folder/'best.pt', model, meta) != stop.epoch:
        raise RuntimeError('Selected epoch mismatch')
    scores = predict(model, data)
    labels = data.y[torch.as_tensor(test, device=device, dtype=torch.long)].cpu().numpy()
    result = dict(fold=meta['fold'], best_epoch=stop.epoch, epochs=len(history),
                  selection=key, validation_score=stop.best, **metrics(labels, scores[test]))
    export_predictions(folder/'test_predictions.csv', data, scores, test)
    save_json(folder/'metrics.json', result)
    return result


def train_cv(data, folds, profile, dataset, seed, output, factory=build_model, experiment=None):
    if len(folds) != 5:
        raise ValueError('Expected five folds')
    labeled = np.flatnonzero(np.logical_or.reduce(data.masks))
    for partition in list(folds) + [[f[2] for f in folds]]:
        if not np.array_equal(np.sort(np.concatenate(partition)), labeled):
            raise ValueError('Overlapping or incomplete partitions')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    info = identity(data, profile, dataset)
    if experiment is not None:
        info["experiment"] = experiment
        info["model"]["kwargs"]["omics_dim"] = data.omics_dim
    save_json(output/'config.json', dict(**info, base_seed=seed, optimizer='Adam', lr=0.001,
              weight_decay=0.0001, epochs=500, patience=50, selection=selection(profile),
              threshold=0.5, device=str(data.x.device), torch_version=str(torch.__version__)))
    results = []
    for i, split in enumerate(folds):
        meta = dict(**info, fold=i+1, seed=seed+i)
        row = train_fold(data, split, output/('fold_%02d'%(i+1)), meta, factory)
        results.append(row)
        print(row, flush=True)
    save_json(output/'summary.json', summarize(results))
    write_rows(output/'fold_metrics.csv', results)

