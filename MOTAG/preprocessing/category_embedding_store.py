"""Lazy, keyed [node,category,dimension] access without duplicating six matrices."""
import json
from pathlib import Path
import numpy as np
from prepare_ppi_gene_text import hash_file,network_identity


class CategoryEmbeddingStore:
    def __init__(self,prepared,bundle):
        self.prepared=Path(prepared).resolve(); self.bundle=Path(bundle).resolve(); self.cache={}
        self.report=json.loads((self.prepared/'category_report.json').read_text(encoding='utf-8'))
        encoded=json.loads((self.bundle/'encoding_report.json').read_text(encoding='utf-8'))
        if self.report['status']!='complete' or encoded['status']!='complete': raise ValueError('Incomplete preparation/encoding')
        self.categories=self.report['categories']
        if encoded['categories']!=self.categories: raise ValueError('Category order mismatch')
        if encoded['contract']['prepared_report_sha256']!=hash_file(self.prepared/'category_report.json'):
            raise ValueError('Encoding was produced for a different preparation')
        for name in ('pair_keys.npy','text_sha256.npy'):
            self._verify_prepared(name)
        for name in ('embeddings.npy','pair_keys.npy','text_sha256.npy'):
            if hash_file(self.bundle/name)!=encoded['outputs'][name]: raise ValueError('Embedding bundle changed: '+name)
        self.matrix=np.load(self.bundle/'embeddings.npy',mmap_mode='r',allow_pickle=False)
        keys=np.load(self.bundle/'pair_keys.npy',allow_pickle=False)
        hashes=np.load(self.bundle/'text_sha256.npy',allow_pickle=False)
        expected=np.load(self.prepared/'pair_keys.npy',allow_pickle=False)
        expected_hashes=np.load(self.prepared/'text_sha256.npy',allow_pickle=False)
        if keys.ndim!=1 or hashes.shape!=keys.shape or keys.dtype.kind!='U' or hashes.dtype.kind!='U':
            raise ValueError('Keys and hashes must be 1D Unicode arrays')
        if self.matrix.ndim!=2 or len(self.matrix)!=len(keys) or self.matrix.shape[1]<=0 or self.matrix.dtype!=np.float32:
            raise ValueError('Expected float32 vectors [K,D]')
        if len(set(keys))!=len(keys) or set(keys)!=set(expected): raise ValueError('Duplicate, missing or extra category keys')
        physical={key:i for i,key in enumerate(keys)}
        self.order=np.asarray([physical[key] for key in expected],dtype=np.int64)
        if not np.array_equal(hashes[self.order],expected_hashes): raise ValueError('Category text hash mismatch')
        for start in range(0,len(self.matrix),4096):
            if not np.isfinite(self.matrix[start:start+4096]).all(): raise ValueError('Non-finite vectors')
        self.expected_keys=expected
        self.embedding_dim=self.matrix.shape[1]

    def _verify_prepared(self,relative):
        if hash_file(self.prepared/relative)!=self.report['outputs'][str(relative)]['sha256']:
            raise ValueError('Prepared file modified: '+str(relative))

    def _network(self,name):
        if name in self.cache: return self.cache[name]
        metadata=self.report['networks'][name]
        _,current=network_identity(Path(metadata['path']))
        if current['node_order_sha256']!=metadata['node_order_sha256']: raise ValueError('Original H5 node order/shapes changed')
        folder=Path('networks')/name
        for filename in ('node_to_category_row.npy','category_mask.npy','gene_keys.npy'): self._verify_prepared(folder/filename)
        rows=np.load(self.prepared/folder/'node_to_category_row.npy',allow_pickle=False)
        mask=np.load(self.prepared/folder/'category_mask.npy',allow_pickle=False)
        keys=np.load(self.prepared/folder/'gene_keys.npy',allow_pickle=False)
        if rows.shape!=(metadata['node_count'],len(self.categories)) or rows.dtype!=np.int64: raise ValueError('Invalid network category rows')
        if mask.dtype!=np.bool_ or not np.array_equal(mask,rows>=0): raise ValueError('Invalid category mask')
        if len(keys)!=len(rows) or np.any(rows < -1) or np.any(rows>=len(self.order)): raise ValueError('Invalid node index')
        for i,j in zip(*np.where(mask)):
            if self.expected_keys[rows[i,j]]!=keys[i]+'|'+self.categories[j]: raise ValueError('Node/category identity mismatch')
        self.cache[name]=(rows,mask)
        return rows,mask

    def get(self,network,node_indices=None):
        """Return numpy X [B,C,D], bool mask [B,C]. Original H5 node indices."""
        rows,mask=self._network(network)
        if node_indices is not None:
            ids=np.asarray(node_indices)
            if ids.ndim!=1 or ids.dtype.kind not in ('i','u') or np.any(ids<0) or np.any(ids>=len(rows)):
                raise ValueError('Node indices must be an in-range 1D integer array')
            rows=rows[ids]; mask=mask[ids]
        x=np.zeros((*rows.shape,self.embedding_dim),dtype=np.float32)
        x[mask]=self.matrix[self.order[rows[mask]]]
        return x,mask.copy()
