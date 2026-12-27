"""Table 2 fixed partitions and node ordering."""
from pathlib import Path
from types import SimpleNamespace
import csv
import numpy as np
import scipy.sparse as sp
import torch
import h5py
from torch_sparse import SparseTensor


def genes(root):
    with (root/'common/gene_index.tsv').open(encoding='utf-8-sig') as fp:
        rows = list(csv.DictReader(fp, delimiter='\t'))
    if any(int(r['node_index']) != i for i, r in enumerate(rows)):
        raise ValueError('Node indices must be consecutive')
    return [r['gene_symbol'] for r in rows]


def align_text(root, h5, mapping, output):
    names = genes(Path(root))
    with Path(mapping).open(encoding='utf-8-sig') as fp:
        rows = list(csv.DictReader(fp))
    ids = np.array([int(r['source_row']) for r in rows])
    if [r['gene'] for r in rows] != names or np.any(ids < 0):
        raise ValueError('Invalid alignment')
    with h5py.File(h5, 'r') as f:
        source = f['gene_names'][:]
        if source.ndim == 2:
            source = source[:, 1]
        if source[ids].astype(str).tolist() != names:
            raise ValueError('Source symbols differ')
        with Path(output).open('xb') as dest:
            np.savez_compressed(dest, genes=names, source_row=ids,
                                text=f['text_embeddings'][:][ids], mask=f['text_mask'][:][ids].astype(bool))


def load_cancer(base, cancer, device='cpu', mapping=None):
    base = Path(base)
    root = base/'CPDB_15cancer_unified'
    if cancer not in [p.name for p in (root/'cancers').iterdir() if p.is_dir()]:
        raise ValueError('Unknown cancer')
    folder = root/'cancers'/cancer
    names = genes(root)
    n = len(names)
    columns = (root/'common/features_48_columns.txt').read_text().splitlines()
    indices = [columns.index(key+': '+cancer) for key in ('MF','METH','GE')]
    x = np.load(root/'common/features_48_standardized.npy')[:, indices]
    if not np.array_equal(x, np.load(folder/'features_3.npy')) or not np.isfinite(x).all():
        raise ValueError('Unexpected omics channels')
    y = np.load(folder/'labels_ternary.npy').reshape(-1)
    if len(y) != n or not np.isin(y, [-1,0,1]).all():
        raise ValueError('Invalid ternary labels')
    g = sp.load_npz(root/'network/A_binary.npz').tocsr()
    if g.shape != (n,n) or (g != g.T).nnz or not np.all(g.data == 1):
        raise ValueError('Expected symmetric binary CPDB')
    coo = g.tocoo()
    adj = SparseTensor(row=torch.LongTensor(coo.col), col=torch.LongTensor(coo.row),
                       value=torch.ones(coo.nnz), sparse_sizes=g.shape)
    with np.load(base/'text_aligned.npz') as z:
        text, mask = z['text'], z['mask']
        with (Path(mapping) if mapping else base/'text_alignment.csv').open(encoding='utf-8-sig') as fp:
            rows = list(csv.DictReader(fp))
        if [r['gene'] for r in rows] != names or not np.array_equal(z['source_row'], [int(r['source_row']) for r in rows]):
            raise ValueError('Gene order mismatch')
        if text.shape != (n,5,768) or mask.shape != (n,5):
            raise ValueError('Text alignment mismatch')
    folds = []
    labeled = np.flatnonzero(y >= 0)
    for i in range(1,6):
        path = root/'splits'/cancer/('fold_%d'%i)
        parts = tuple(np.load(path/(k+'_idx.npy')) for k in ('train','val','test'))
        if not np.array_equal(np.sort(np.concatenate(parts)), labeled):
            raise ValueError('Split overlap or missing labels')
        folds.append(parts)
    if not np.array_equal(np.sort(np.concatenate([v[2] for v in folds])), labeled):
        raise ValueError('Invalid outer test coverage')
    return SimpleNamespace(names=names, x=torch.tensor(x,dtype=torch.float32,device=device),
        y=torch.tensor(y,dtype=torch.long,device=device), text=torch.from_numpy(text).to(device),
        text_mask=torch.from_numpy(mask).bool().to(device), adj=adj.to(device),
        masks=[y>=0], omics_dim=1, active_codes=('mut','meth','exp')), folds

