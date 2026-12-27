"""Export independent text files after exact source-row and graph audit."""
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from motag.emogi import NETWORKS, sha, strings

def prepare(name, source, base, root):
    ROOT=Path(root)
    (ROOT/"checks").mkdir(parents=True,exist_ok=True)
    d=Path(base)/('EMOGI_'+name)
    source=Path(source)/(NETWORKS[name]+'_with_text.h5')
    out=ROOT/'data'/'text'/(name+'_text.h5')
    gp=ROOT/'data'/'graphs'/(name+'_graph.h5')
    if out.exists() or gp.exists(): raise FileExistsError('Refusing to overwrite '+name)
    a=pd.read_csv(str(d/'features.csv')); l=pd.read_csv(str(d/'y_and_masks.csv'))
    n=len(a); ids=a.node_id.values
    if not np.array_equal(ids,l.node_id.values): raise ValueError('Label order differs')
    with h5py.File(str(source),'r') as f:
        if f.attrs.get('text_status')!='complete': raise ValueError('Incomplete source')
        if not np.array_equal(strings(f['feature_names'][:]),a.columns[1:]): raise ValueError('Column mismatch')
        if not np.allclose(f['features'][:],a.iloc[:,1:].values,rtol=0,atol=1e-6): raise ValueError('Feature rows mismatch')
        for k in l.columns[1:]:
            if not np.array_equal(f[k][:].reshape(-1),l[k].values): raise ValueError('Label mismatch: '+k)
        names=f['gene_names'][:]; ensembl=strings(names[:,0]); symbols=strings(names[:,1])
        expected=np.array([v if v else 'UNMAPPED_COL0_'+str(i) for i,v in enumerate(ensembl)])
        if not np.array_equal(expected,ids): raise ValueError('Gene identity mismatch')
        blocks=[]
        for start in range(0,n,256): blocks.append(sp.csr_matrix(f['network'][start:start+256]))
        g=sp.vstack(blocks,format='csr').astype('float32')
        source_self_loops=int(np.count_nonzero(g.diagonal()))
        # DRIVE edge exports omit the diagonal. Match the CSV graph exactly.
        g.setdiag(0); g.eliminate_zeros()
        if (g!=g.T).nnz or not np.isfinite(g.data).all() or (g.data<0).any(): raise ValueError('Invalid original graph')
        e=pd.read_csv(str(d/'network_edges.tsv'),sep='\t')
        first={}
        for i,k in enumerate(ids): first.setdefault(k,i)
        u=e.node_u.map(first); v=e.node_v.map(first)
        if u.isna().any() or v.isna().any(): raise ValueError('Unknown endpoint')
        projected_csv=pd.DataFrame(dict(u=u.values.astype(int),v=v.values.astype(int),w=e.weight.values))
        if not np.isfinite(projected_csv.w).all() or (projected_csv.w<0).any(): raise ValueError('Invalid CSV weights')
        projected_csv=projected_csv.groupby(['u','v'],sort=False).w.max().reset_index()
        csv=sp.coo_matrix((projected_csv.w.values,(projected_csv.u.values,projected_csv.v.values)),shape=(n,n)).tocsr()
        csv=csv.maximum(csv.T)
        # ID projection is lossless for unique IDs. For duplicated IDs verify
        # the entire projected reference graph, then preserve distinct source rows.
        coo=g.tocoo(); mapping=np.array([first[k] for k in ids])
        proj=pd.DataFrame(dict(u=mapping[coo.row],v=mapping[coo.col],w=coo.data)).groupby(['u','v'],sort=False).w.max().reset_index()
        projected=sp.coo_matrix((proj.w.values,(proj.u.values,proj.v.values)),shape=g.shape).tocsr()
        if (projected!=csv).nnz: raise ValueError('CSV/reference graph differs after identity projection')
        for p in (out.parent,gp.parent): p.mkdir(parents=True,exist_ok=True)
        with h5py.File(str(gp),'w') as gf:
            for k,z in [('weight',g.data),('indices',g.indices),('indptr',g.indptr)]: gf.create_dataset(k,data=z,compression='gzip')
            gf.attrs['duplicate_policy']='preserve source rows; graph verified after CSV ID projection'
        dt=h5py.string_dtype('utf-8')
        with h5py.File(str(out),'w') as t:
            for k,z in [('node_id',ids),('node_key',[name+':'+str(i) for i in range(n)]),('ensembl_id',ensembl),('gene_symbol',symbols),('feature_names',list(a.columns[1:])),('text_category_names',strings(f['text_category_names'][:]))]:
                t.create_dataset(k,data=np.asarray(z,dtype=object),dtype=dt)
            for k in ('text_embeddings','text_mask'):
                t.create_dataset(k,data=f[k][:],compression='gzip',compression_opts=1)
            t.attrs['csv_sha256']=json.dumps({fn:sha(d/fn) for fn in ('features.csv','y_and_masks.csv','network_edges.tsv')})
            t.attrs['source_path']=str(source)
            t.attrs['source_sha256']=sha(source)
            t.attrs['graph_sha256']=sha(gp)
            t.attrs['alignment']='exact feature columns/values, labels/masks, Ensembl identities and projected graph verified'
            t.attrs['text_status']='complete'
        report=dict(network=name,nodes=n,edges=int(g.nnz),csv_projected_duplicate_edges=int(len(e)-len(projected_csv)),omitted_source_self_loops=source_self_loops,duplicate_rows=int(a.node_id.duplicated().sum()),
                    unmapped_ids=int(a.node_id.str.startswith('UNMAPPED').sum()),text_file=str(out),graph_file=str(gp),
                    text_sha256=sha(out),source=str(source),status='verified')
    (ROOT/'checks'/(name+'_alignment.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)
    return report


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    for arg in ('h5','csv','output'):
        p.add_argument('--'+arg, type=Path, required=True)
    args = p.parse_args()
    prepare('CPDB', args.h5, args.csv, args.output)
