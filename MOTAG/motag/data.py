"""Data, sparse graph, reproducible splits and binary metrics (Python 3.8)."""
import json
import random
from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np
import torch
from torch_sparse import SparseTensor
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, auc
from sklearn.metrics import f1_score

OMICS = ('mut', 'meth', 'exp', 'cnv')
CATEGORIES = ('ncbi_summary', 'go_bp', 'go_mf', 'go_cc', 'uniprot_mechanism')
CORE_CATEGORIES = CATEGORIES[:3]
MODEL_VARIANTS = ('core3_uniform', 'core3_query', 'full5_query', 'full5_uniform', 'core3_text_query', 'core3_residual_text_query', 'core3_shared_equal_gate')


def decode(values):
    return [v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in values]


def load_data(data_dir, dataset, drop_omics='cnv', device='cpu', text_control='actual', seed=42):
    matches = [p for p in Path(data_dir).glob('*_with_text.h5')
               if p.name.lower() == (dataset + '_with_text.h5').lower()]
    if len(matches) != 1:
        raise FileNotFoundError('Expected exactly one augmented H5 for ' + dataset)
    dropped = set(filter(None, (x.strip().lower() for x in drop_omics.split(','))))
    if dropped - set(OMICS) or dropped == set(OMICS):
        raise ValueError('Invalid drop_omics; retain at least one view')
    active = tuple(c for c in OMICS if c not in dropped)
    with h5py.File(str(matches[0]), 'r') as f:
        if f.attrs.get('text_status') != 'complete':
            raise ValueError('Text export is not complete')
        categories = decode(f['text_category_names'][:])
        if tuple(categories) != CATEGORIES:
            raise ValueError('Unexpected knowledge block order: ' + str(categories))
        x = f['features'][:].astype('float32')
        n = len(x)
        if x.ndim != 2 or x.shape[1] not in (4, 64):
            raise ValueError('Expected four omics blocks, each width 1 or 16')
        width = x.shape[1] // 4
        x = np.concatenate([x[:, i*width:(i+1)*width]
                            for i,c in enumerate(OMICS) if c in active], axis=1)
        t = f['text_embeddings'][:].astype('float32')
        tm = f['text_mask'][:].astype(bool)
        if t.shape != (n, 5, 768) or tm.shape != (n, 5):
            raise ValueError('Text shape does not match node count')
        t[~tm] = 0
        if not np.isfinite(x).all() or not np.isfinite(t).all():
            raise ValueError('Nonfinite valid features/text')
        masks = [f['mask_' + s][:].astype(bool).reshape(-1) for s in ('train','val','test')]
        ys = [f['y_' + s][:].reshape(-1) for s in ('train','val','test')]
        if any(len(v) != n for v in masks + ys):
            raise ValueError('Label/mask node count mismatch')
        if (sum(m.astype(int) for m in masks) > 1).any():
            raise ValueError('Original train/val/test masks overlap')
        if any(not np.isin(y, [0, 1]).all() for y in ys):
            raise ValueError('Only binary labels supported')
        y = np.zeros(n, dtype='float32')
        for mask, labels in zip(masks, ys):
            y[mask] = labels[mask]
        raw_names = f['gene_names'][:]
        names = decode(raw_names[:,1] if raw_names.ndim == 2 else raw_names)
        graph = f['network']
        if graph.shape != (n,n):
            raise ValueError('Network must match node order and count')
        rows, cols, vals = [], [], []
        for start in range(0,n,128):
            block = graph[start:start+128]
            if not np.isfinite(block).all() or (block < 0).any():
                raise ValueError('GCN requires finite nonnegative edge weights')
            r,c = np.nonzero(block)
            rows.append(torch.from_numpy(r.astype('int64') + start))
            cols.append(torch.from_numpy(c.astype('int64')))
            vals.append(torch.from_numpy(block[r,c].astype('float32')))
    if text_control == 'zero':
        t[:] = 0
        tm[:] = False
    elif text_control == 'shuffle':
        perm = np.random.RandomState(seed).permutation(n)
        t,tm = t[perm],tm[perm]
    elif text_control != 'actual':
        raise ValueError('Invalid text control')
    # PyG sparse message passing expects adj_t: row=target, col=source.
    adj = SparseTensor(row=torch.cat(cols), col=torch.cat(rows), value=torch.cat(vals),
                       sparse_sizes=(n,n)).coalesce().to(device)
    return SimpleNamespace(x=torch.from_numpy(x).to(device),
        text=torch.from_numpy(t).to(device), text_mask=torch.from_numpy(tm).to(device),
        y=torch.from_numpy(y).to(device), adj=adj, masks=masks, names=names,
        active_codes=active, omics_dim=width, categories=categories, path=str(matches[0]))


def make_splits(data, mode='cv', folds=5, seed=42, val_ratio=0.2):
    y = data.y.cpu().numpy()
    if mode == 'fixed':
        result = [tuple(np.flatnonzero(m) for m in data.masks)]
    else:
        ids = np.flatnonzero(np.logical_or.reduce(data.masks))
        if np.bincount(y[ids].astype(int), minlength=2).min() < folds:
            raise ValueError('Each label class must have at least cv_folds nodes')
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        result = []
        for fold,(tr,te) in enumerate(cv.split(ids,y[ids])):
            train, val = train_test_split(ids[tr], test_size=val_ratio,
                stratify=y[ids[tr]], random_state=seed+fold)
            result.append((train,val,ids[te]))
    for split in result:
        for ids in split:
            if len(ids) == 0 or len(np.unique(y[ids])) != 2:
                raise ValueError('Each train/val/test split must contain both classes')
        if any(np.intersect1d(split[i],split[j]).size for i,j in ((0,1),(0,2),(1,2))):
            raise ValueError('Split overlap')
    return result



