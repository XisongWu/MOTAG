"""Filter the gene-text union of six PPI networks and preserve H5 node order.

Requires numpy and h5py. Reads gene_names and shapes only, never the adjacency
values, labels or omics features. No embedding model is called.
"""
import argparse
import collections
import csv
import datetime
import gzip
import hashlib
import json
import re
from pathlib import Path

import h5py
import numpy as np

NETWORKS = ('CPDB','IREF_2015','IREF','MULTINET','PCNET','STRINGdb')


def dumps(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'))


def hash_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def hash_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def normalize_ensembl(value):
    value=value.strip()
    return re.sub(r'^(ENSG\d+)\.\d+$',r'\1',value)


def network_identity(path):
    """Fingerprint node identity/order and shapes, not adjacency contents."""
    with h5py.File(path,'r') as f:
        if 'gene_names' not in f or f['gene_names'].ndim!=2 or f['gene_names'].shape[1]!=2:
            raise ValueError(f'{path}: expected gene_names[N,2]')
        names=f['gene_names'].asstr()[:].tolist()
        n=len(names)
        if f['network'].shape!=(n,n):
            raise ValueError(f'{path}: adjacency/node count mismatch')
        shapes={key:list(f[key].shape) for key in ('gene_names','network','features','features_raw','mask_train','mask_val','mask_test','y_train','y_val','y_test') if key in f}
        for key,shape in shapes.items():
            if not shape or shape[0]!=n:
                raise ValueError(f'{path}: {key} is not node aligned')
    fingerprint=hash_text(dumps({'gene_names':names,'shapes':shapes}))
    return names,dict(path=str(Path(path).resolve()),node_count=n,shapes=shapes,
        node_order_sha256=fingerprint,file_size=Path(path).stat().st_size,
        file_mtime_ns=Path(path).stat().st_mtime_ns,
        fingerprint_scope='gene_names values and order + node-aligned dataset shapes; not adjacency contents')


class GeneIndex:
    def __init__(self):
        self.ensembl=collections.defaultdict(set)
        self.symbol=collections.defaultdict(set)
        self.alias=collections.defaultdict(set)
        self.folded=collections.defaultdict(set)
        self.genes={}

    def add(self,g):
        gid=str(g['gene_id'])
        if str(g.get('tax_id'))!='9606':
            raise ValueError('Only tax_id 9606 is supported')
        self.genes[gid]={'symbol':g.get('symbol',''),'gene_type':g.get('type','UNKNOWN')}
        for e in g.get('ensembl_gene_ids',[]): self.ensembl[normalize_ensembl(e)].add(gid)
        symbol=g.get('symbol','')
        if symbol:
            self.symbol[symbol].add(gid)
            self.folded[symbol.casefold()].add(gid)
        for alias in g.get('synonyms',[]):
            self.alias[alias].add(gid)
            self.folded[alias.casefold()].add(gid)

    def resolve(self,ensembl,symbol,allow_symbols=True,allow_casefold=True):
        e=normalize_ensembl(ensembl)
        s=symbol.strip()
        ec=self.ensembl.get(e,set())
        sc=self.symbol.get(s,set())
        ac=self.alias.get(s,set())
        fc=self.folded.get(s.casefold(),set()) if s and allow_casefold else set()
        # Exact current symbol has precedence over historical aliases.
        named=sc or ac or fc
        name_kind='current_symbol' if sc else 'alias' if ac else 'casefold_symbol_or_alias'
        candidates={'ensembl':sorted(ec),'current_symbol':sorted(sc),'alias':sorted(ac),'casefold':sorted(fc)}
        gid=''; method=''; status='unmatched'
        if ec:
            if named and not ec.intersection(named):
                status='id_symbol_conflict'
            elif len(ec)==1:
                gid=next(iter(ec)); method='ensembl'; status='matched'
            elif allow_symbols and len(ec.intersection(named))==1:
                gid=next(iter(ec.intersection(named))); method='ensembl_disambiguated_by_'+name_kind; status='matched'
            else:
                status='ambiguous_ensembl'
        elif allow_symbols and named:
            if len(named)==1:
                gid=next(iter(named)); method=name_kind+'_fallback'; status='matched'
            else:
                status='ambiguous_symbol_or_alias'
        elif not allow_symbols:
            status='no_ensembl_match'
        return dict(ncbi_gene_id=gid,gene_key='9606:'+gid if gid else '',
            match_status=status,match_method=method,normalized_ensembl=e,
            ensembl_state='missing' if not e else 'recognized' if ec else 'not_in_ncbi',
            candidates=candidates)


def read_index(path):
    index=GeneIndex()
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            g=json.loads(line).get('gene',{})
            if g.get('gene_id'): index.add(g)
    return index


def write_tsv(path,columns,rows):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,delimiter='\t',extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:dumps(row.get(k,'')) if isinstance(row.get(k), (list,dict)) else row.get(k,'') for k in columns})


def prepare(args):
    root=args.root.resolve()
    source=(args.source or root/'processed/human_all_v2/gene_texts.jsonl.gz').resolve()
    ncbi=root/'raw/ncbi/human_gene_reports.jsonl.gz'
    output=(args.output or root/'ppi_alignment'/datetime.datetime.now().strftime('run_%Y%m%d_%H%M%S')).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose a new/empty output directory; previous results are never overwritten')
    for p in (source,ncbi):
        if not p.is_file(): raise FileNotFoundError(p)
    paths={name:args.networks_dir/(name+'_multiomics.h5') for name in NETWORKS}
    for p in paths.values():
        if not p.is_file(): raise FileNotFoundError(p)
    output.mkdir(parents=True,exist_ok=True)
    report={'status':'running','schema_version':'1.0','selection':'union of resolved genes across all six networks',
        'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'source':{'path':str(source),'sha256':hash_file(source)},
        'ncbi_id_source':{'path':str(ncbi),'sha256':hash_file(ncbi)},
        'script_sha256':hash_file(__file__),
        'options':{'symbol_fallback':not args.ensembl_only,'casefold_fallback':not args.no_casefold},
        'networks':{}}
    manifest=output/'alignment_report.json'
    manifest.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    try:
        index=read_index(ncbi)
        nodes={}; membership=collections.defaultdict(set)
        for name,path in paths.items():
            names,identity=network_identity(path)
            rows=[]
            for i,(e,s) in enumerate(names):
                r=index.resolve(e,s,not args.ensembl_only,not args.no_casefold)
                r.update(node_index=i,input_ensembl=e,input_symbol=s,tax_id='9606')
                r['canonical_symbol']=index.genes[r['ncbi_gene_id']]['symbol'] if r['ncbi_gene_id'] else ''
                r['gene_type']=index.genes[r['ncbi_gene_id']]['gene_type'] if r['ncbi_gene_id'] else ''
                if r['ncbi_gene_id']: membership[r['ncbi_gene_id']].add(name)
                rows.append(r)
            nodes[name]=rows
            report['networks'][name]=identity
            print(name, len(rows),dict(collections.Counter(r['match_status'] for r in rows)),flush=True)

        # Only minimal metadata are held in memory; full nested text records are streamed twice.
        catalog={}; embeddings=[]
        with gzip.open(source,'rt',encoding='utf-8') as f:
            for line in f:
                r=json.loads(line); gid=r['ncbi_gene_id']
                if r['tax_id']!='9606' or gid not in membership: continue
                if gid in catalog: raise ValueError(f'Duplicate source key: 9606:{gid}')
                text=r['combined_text']
                row={'text_row':len(catalog),'embedding_row':len(embeddings) if text.strip() else -1,
                    'gene_key':'9606:'+gid,'tax_id':'9606','ncbi_gene_id':gid,'symbol':r['symbol'],
                    'gene_type':r['gene_type'],'networks':sorted(membership[gid]),
                    'text_sha256':hash_text(text),'text_characters':len(text),
                    'has_text':bool(text.strip())}
                catalog[gid]=row
                if row['has_text']: embeddings.append(row)
        with gzip.open(output/'network_gene_texts.jsonl.gz','wt',encoding='utf-8') as selected, \
                (output/'embedding_inputs.jsonl').open('w',encoding='utf-8') as ef:
            count=0
            with gzip.open(source,'rt',encoding='utf-8') as f:
                for line in f:
                    r=json.loads(line); gid=r['ncbi_gene_id']
                    if r['tax_id']!='9606' or gid not in catalog: continue
                    c=catalog[gid]
                    if c['text_row']!=count or hash_text(r['combined_text'])!=c['text_sha256']:
                        raise ValueError('Source order/text changed between passes')
                    selected.write(dumps(dict(r,**{k:c[k] for k in ('text_row','embedding_row','gene_key','networks')}))+'\n')
                    if c['has_text']:
                        ef.write(dumps(dict(embedding_row=c['embedding_row'],gene_key=c['gene_key'],
                            tax_id='9606',ncbi_gene_id=gid,symbol=r['symbol'],text=r['combined_text'],text_sha256=c['text_sha256']))+'\n')
                    count+=1
        assert count==len(catalog)
        cat_columns=['text_row','embedding_row','gene_key','tax_id','ncbi_gene_id','symbol','gene_type','networks','text_sha256','text_characters','has_text']
        write_tsv(output/'gene_catalog.tsv',cat_columns,catalog.values())
        write_tsv(output/'embedding_manifest.tsv',['embedding_row','gene_key','tax_id','ncbi_gene_id','symbol','text_sha256','text_characters'],embeddings)

        node_columns=['node_index','input_ensembl','input_symbol','normalized_ensembl','ensembl_state',
            'tax_id','ncbi_gene_id','gene_key','canonical_symbol','gene_type','match_status','match_method',
            'text_row','embedding_row','text_status','candidates']
        network_dir=output/'networks'; network_dir.mkdir()
        issues=[]
        for name,rows in nodes.items():
            directory=network_dir/name; directory.mkdir()
            for r in rows:
                c=catalog.get(r['ncbi_gene_id'])
                r['text_row']=c['text_row'] if c else -1
                r['embedding_row']=c['embedding_row'] if c else -1
                r['text_status']='available' if c and c['has_text'] else 'empty_text' if c else 'missing_source_record' if r['ncbi_gene_id'] else 'unresolved_gene'
                if r['text_status']!='available' or r['match_method']!='ensembl':
                    issues.append(dict(r,network=name))
            text_rows=np.array([r['text_row'] for r in rows],dtype=np.int64)
            embedding_rows=np.array([r['embedding_row'] for r in rows],dtype=np.int64)
            masks={'gene_matched_mask':np.array([bool(r['ncbi_gene_id']) for r in rows]),
                'catalog_mask':text_rows>=0,'has_text_mask':embedding_rows>=0,
                'id_based_mask':np.array([r['match_method'].startswith('ensembl') for r in rows]),
                'fallback_mask':np.array([bool(r['match_method']) and not r['match_method'].startswith('ensembl') for r in rows])}
            np.save(directory/'node_to_text_row.npy',text_rows)
            np.save(directory/'node_to_embedding_row.npy',embedding_rows)
            np.savez_compressed(directory/'masks.npz',**masks)
            write_tsv(directory/'nodes.tsv',node_columns,rows)
            stats=report['networks'][name]
            stats.update(matched_nodes=int(masks['gene_matched_mask'].sum()),
                text_available_nodes=int(masks['has_text_mask'].sum()),missing_text_nodes=int((~masks['has_text_mask']).sum()),
                unique_matched_genes=len({r['ncbi_gene_id'] for r in rows if r['ncbi_gene_id']}),
                repeated_gene_nodes=int(masks['gene_matched_mask'].sum())-len({r['ncbi_gene_id'] for r in rows if r['ncbi_gene_id']}),
                match_status_counts=dict(collections.Counter(r['match_status'] for r in rows)),
                match_method_counts=dict(collections.Counter(r['match_method'] for r in rows if r['match_method'])),
                text_status_counts=dict(collections.Counter(r['text_status'] for r in rows)))
            (directory/'network_metadata.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
        write_tsv(output/'mapping_review.tsv',['network',*node_columns],issues)
        contract={'format':'NPZ without pickles',
            'required_arrays':{'embeddings':'float32 [K,D], finite values','gene_keys':'Unicode string [K], e.g. 9606:7157',
                               'text_sha256':'Unicode string [K], full input-text hash'},
            'expected_rows':len(embeddings),'key_order_sha256':hash_text(dumps([c['gene_key'] for c in embeddings])),
            'embedding_inputs_sha256':hash_file(output/'embedding_inputs.jsonl'),
            'rules':['Rows may be shuffled only when keys and hashes are shuffled together.',
                'No duplicate, missing or extra keys; hashes must match embedding_manifest.tsv.',
                'Missing network rows are -1 and must never be used as numpy gather indices.',
                'Aligner zero-fills missing rows and emits an explicit mask.',
                'No embeddings have been generated by this preparation step.']}
        (output/'embedding_contract.json').write_text(json.dumps(contract,ensure_ascii=False,indent=2),encoding='utf-8')
        report['union']={'resolved_gene_ids':len(membership),'selected_text_records':len(catalog),
            'embedding_input_genes':len(embeddings),'empty_text_records':sum(not c['has_text'] for c in catalog.values()),
            'resolved_ids_absent_from_text_source':sorted(set(membership)-set(catalog)),
            'genes_shared_by_all_six':sum(len(v)==6 for v in membership.values())}
        report['outputs']={str(p.relative_to(output)):{'bytes':p.stat().st_size,'sha256':hash_file(p)} for p in sorted(output.rglob('*')) if p.is_file() and p!=manifest}
        report['status']='complete'
    except Exception as e:
        report.update(status='failed',error=repr(e))
        raise
    finally:
        manifest.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Complete:',output,report['union'],flush=True)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--networks-dir',type=Path,required=True)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--ensembl-only',action='store_true',help='No symbol-based fallback or disambiguation')
    parser.add_argument('--no-casefold',action='store_true',help='Disable unique case-normalized symbol/alias fallback')
    prepare(parser.parse_args())


if __name__=='__main__': main()

