"""Strict DRIVE CSV + separate ACT-CTP text loader. Python 3.8."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch_sparse import SparseTensor

NETWORKS = dict(CPDB='CPDB', STRINGdb='STRINGdb', IRefIndex='IREF',
                IRefIndex_2015='IREF_2015', Multinet='MULTINET', PCNet='PCNET')
CATEGORIES = ('ncbi_summary','go_bp','go_mf','go_cc','uniprot_mechanism')
OMICS = ('mut','meth','exp','cnv')
ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    h = hashlib.sha256()
    with open(str(path),'rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def canonical(name):
    for k,v in NETWORKS.items():
        if name.lower() in (k.lower(),v.lower()):
            return k
    raise ValueError('Unknown network: '+name)

def strings(a):
    return np.array([v.decode() if isinstance(v,bytes) else str(v) for v in a])

def read_csv(base, name):
    name = canonical(name)
    d = Path(base)/('EMOGI_'+name)
    a = pd.read_csv(str(d/'features.csv'))
    l = pd.read_csv(str(d/'y_and_masks.csv'))
    if not np.array_equal(a.node_id.values,l.node_id.values):
        raise ValueError('Feature/label row identities differ; duplicate IDs forbid implicit joins')
    cols = list(a.columns[1:])
    cancers = [c.split(': ',1)[1] for c in cols[:16]]
    expected = [p+': '+c for p in ('MF','METH','GE','CNA') for c in cancers]
    if len(set(cancers)) != 16 or cols != expected:
        raise ValueError('Unexpected omics column order')
    x = a.iloc[:,1:].values.astype('float32')
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite omics')
    e = pd.read_csv(str(d/'network_edges.tsv'),sep='\t')
    # Duplicate Ensembl IDs describe distinct source rows. Never keep-first.
    grouped = a.groupby('node_id',sort=False).indices
    referenced = set(e.node_u)|set(e.node_v)
    ambiguous = [k for k,idx in grouped.items() if len(idx)>1 and k in referenced]
    if ambiguous:
        raise ValueError('Ambiguous edge endpoint IDs require source graph resolution: '+str(ambiguous))
    idx = {k:int(v[0]) for k,v in grouped.items()}
    u = e.node_u.map(idx); v = e.node_v.map(idx)
    if u.isna().any() or v.isna().any():
        raise ValueError('Unknown edge endpoint')
    w = e.weight.values.astype('float32')
    if not np.isfinite(w).all() or (w<0).any():
        raise ValueError('Invalid edge weight')
    n=len(a)
    g=sp.coo_matrix((w,(u.values.astype('int64'),v.values.astype('int64'))),shape=(n,n)).tocsr()
    if g.nnz != len(e):
        raise ValueError('Duplicate edge entries')
    g=g.maximum(g.T)
    return d,a,l,x,g

def load_data(data_dir, dataset, drop_omics='cnv', device='cpu', text_control='actual', seed=42,
              text_dir=None):
    name=canonical(dataset)
    path=Path(text_dir or ROOT/'data'/'text')/(name+'_text.h5')
    # Verify file provenance before resolving potentially ambiguous edge IDs.
    d=Path(data_dir)/('EMOGI_'+name)
    with h5py.File(str(path),'r') as f:
        if f.attrs.get('text_status')!='complete':
            raise ValueError('Incomplete text export')
        for fn,digest in json.loads(f.attrs['csv_sha256']).items():
            if sha(d/fn)!=digest:
                raise ValueError('CSV changed since alignment: '+fn)
        a=pd.read_csv(str(d/'features.csv')); l=pd.read_csv(str(d/'y_and_masks.csv'))
        if not np.array_equal(a.node_id.values,strings(f['node_id'][:])) or not np.array_equal(a.node_id.values,l.node_id.values):
            raise ValueError('Node order mismatch')
        keys=np.array([name+':'+str(i) for i in range(len(a))])
        if not np.array_equal(keys,strings(f['node_key'][:])):
            raise ValueError('Node keys mismatch')
        graph_path=path.parent.parent/'graphs'/(name+'_graph.h5')
        if sha(graph_path)!=f.attrs['graph_sha256']:
            raise ValueError('Graph cache changed')
        with h5py.File(str(graph_path),'r') as gf:
            g=sp.csr_matrix((gf['weight'][:],gf['indices'][:],gf['indptr'][:]),shape=(len(a),len(a)))
        cols=strings(f['feature_names'][:])
        if not np.array_equal(a.columns[1:],cols):
            raise ValueError('Feature columns mismatch')
        x=a.iloc[:,1:].values.astype('float32')
        t=f['text_embeddings'][:]; tm=f['text_mask'][:].astype(bool)
        categories=tuple(strings(f['text_category_names'][:]))
        names=strings(f['gene_symbol'][:])
    if categories!=CATEGORIES or t.shape!=(len(a),5,768) or tm.shape!=(len(a),5):
        raise ValueError('Text schema mismatch')
    dropped=set(filter(None,drop_omics.split(',')))
    if dropped-set(OMICS) or dropped==set(OMICS):
        raise ValueError('Invalid drop_omics')
    active=tuple(c for c in OMICS if c not in dropped)
    x=np.concatenate([x[:,16*i:16*(i+1)] for i,c in enumerate(OMICS) if c in active],axis=1)
    masks=[l['mask_'+s].values for s in ('train','val','test')]
    ys=[l['y_'+s].values for s in ('train','val','test')]
    if any(not np.isin(v,[0,1]).all() for v in masks+ys):
        raise ValueError('Nonbinary labels/masks')
    masks=[m.astype(bool) for m in masks]
    if (sum(m.astype(int) for m in masks)>1).any():
        raise ValueError('Overlapping masks')
    y=np.zeros(len(a),dtype='float32')
    for m,z in zip(masks,ys): y[m]=z[m]
    t[~tm]=0
    if not np.isfinite(x).all() or not np.isfinite(t).all():
        raise ValueError('Nonfinite inputs')
    if text_control=='zero': t[:]=0; tm[:]=False
    elif text_control=='shuffle':
        p=np.random.RandomState(seed).permutation(len(a)); t,tm=t[p],tm[p]
    elif text_control!='actual': raise ValueError('Unknown text control')
    coo=g.tocoo()
    adj=SparseTensor(row=torch.from_numpy(coo.col.astype('int64')),col=torch.from_numpy(coo.row.astype('int64')),
                     value=torch.from_numpy(coo.data),sparse_sizes=g.shape).coalesce().to(device)
    return SimpleNamespace(x=torch.from_numpy(x).to(device),text=torch.from_numpy(t).to(device),
        text_mask=torch.from_numpy(tm).to(device),y=torch.from_numpy(y).to(device),adj=adj,masks=masks,
        names=names.tolist(),node_ids=a.node_id.values,node_keys=keys,active_codes=active,omics_dim=16,
        categories=list(categories),path=json.dumps(dict(csv=str(d),text=str(path))))
