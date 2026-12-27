"""Write aligned text H5 sidecars, or independent copies of original PPI H5 files."""
import argparse
import json
import shutil
from pathlib import Path
import h5py
import numpy as np
from category_embedding_store import CategoryEmbeddingStore
from prepare_ppi_gene_text import hash_file

def export(prepared,bundle,output,copy_original=False):
    prepared=Path(prepared); bundle=Path(bundle); output=Path(output)
    store=CategoryEmbeddingStore(prepared,bundle)
    output.mkdir(parents=True,exist_ok=True)
    contract=dict(prepared_sha256=hash_file(prepared/'category_report.json'),
                  encoding_sha256=hash_file(bundle/'encoding_report.json'),copy_original=copy_original)
    report={'status':'running','contract':contract,'networks':{}}
    try:
        for name,meta in store.report['networks'].items():
            store._network(name)  # validate original node order and mapping hashes
            target=output/(name+'_with_text.h5' if copy_original else name+'_text.h5')
            source=Path(meta['path'])
            if target.resolve()==source.resolve(): raise ValueError('Cannot overwrite source')
            if target.exists():
                with h5py.File(target,'r') as f:
                    if f.attrs.get('text_contract')!=json.dumps(contract,sort_keys=True) or f.attrs.get('text_status')!='complete':
                        raise ValueError('Existing output has different/incomplete contract: '+str(target))
                    n=meta['node_count']
                    if f['text_embeddings'].shape!=(n,len(store.categories),store.embedding_dim):
                        raise ValueError('Existing output shape mismatch')
                    with h5py.File(source,'r') as original:
                        np.testing.assert_array_equal(f['gene_names'][:],original['gene_names'][:])
                    for start in range(0,n,128):
                        stop=min(n,start+128);values,valid=store.get(name,np.arange(start,stop))
                        np.testing.assert_array_equal(f['text_embeddings'][start:stop],values)
                        np.testing.assert_array_equal(f['text_mask'][start:stop],valid)
                report['networks'][name]={'path':str(target),'sha256':hash_file(target)}
                continue
            temporary=target.with_suffix('.partial.h5')
            if copy_original: shutil.copy2(str(source),str(temporary))
            with h5py.File(temporary,'r+' if copy_original else 'w') as f:
                n=meta['node_count']; c=len(store.categories); d=store.embedding_dim
                if not copy_original:
                    with h5py.File(source,'r') as original: original.copy('gene_names',f)
                f.attrs['text_status']='running'
                f.attrs['text_contract']=json.dumps(contract,sort_keys=True)
                f.attrs['text_source_h5']=str(source.resolve())
                f.attrs['text_node_order_sha256']=meta['node_order_sha256']
                f.create_dataset('text_category_names',data=np.array(store.categories,dtype=object),dtype=h5py.string_dtype('utf-8'))
                keys=np.load(prepared/'networks'/name/'gene_keys.npy',allow_pickle=False)
                f.create_dataset('text_gene_keys',data=keys.astype(object),dtype=h5py.string_dtype('utf-8'))
                x=f.create_dataset('text_embeddings',(n,c,d),dtype='f4',chunks=(min(64,n),c,d),compression='lzf')
                mask=f.create_dataset('text_mask',(n,c),dtype='?',compression='lzf')
                for start in range(0,n,128):
                    stop=min(n,start+128)
                    values,valid=store.get(name,np.arange(start,stop))
                    if not np.allclose(np.linalg.norm(values[valid],axis=-1),1,atol=2e-5):
                        raise ValueError('Non-unit valid embedding')
                    x[start:stop]=values; mask[start:stop]=valid
                f.flush()
                # Full read-back check against keyed store, not merely shapes.
                for start in range(0,n,128):
                    stop=min(n,start+128); values,valid=store.get(name,np.arange(start,stop))
                    np.testing.assert_array_equal(x[start:stop],values)
                    np.testing.assert_array_equal(mask[start:stop],valid)
                f.attrs['text_status']='complete'
            temporary.replace(target)
            report['networks'][name]={'path':str(target),'shape':[n,c,d],'sha256':hash_file(target)}
            print('Aligned and verified:',target,flush=True)
        report['status']='complete'
    except BaseException as e:
        report.update(status='failed',error=repr(e)); raise
    finally:
        (output/'export_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','bundle','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--copy-original',action='store_true')
    a=p.parse_args(); export(a.prepared,a.bundle,a.output,a.copy_original)

if __name__=='__main__': main()
