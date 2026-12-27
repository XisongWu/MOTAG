"""Prepare five independent knowledge channels from the leakage-reduced PPI text."""
import argparse
import collections
import csv
import datetime
import gzip
import json
from pathlib import Path
import numpy as np
from prepare_ppi_gene_text import NETWORKS,hash_file,hash_text,network_identity

CATEGORY_FIELDS = {
    'ncbi_summary': ['ncbi_summary'],
    'go_bp': ['go_bp'],
    'go_mf': ['go_mf'],
    'go_cc': ['go_cc'],
    'uniprot_mechanism': ['uniprot_function','uniprot_catalytic_activity',
        'uniprot_pathway','uniprot_subunit','uniprot_subcellular_location','uniprot_ptm']}
CATEGORIES = list(CATEGORY_FIELDS)


def category_text(record, category):
    fields = CATEGORY_FIELDS[category]
    if len(fields) == 1:
        value = record[fields[0]]
        if not isinstance(value, str): raise ValueError('Expected string')
        return value
    parts = []; seen = set()
    for field in fields:
        value = record[field]
        if not isinstance(value, str): raise ValueError('Expected string: ' + field)
        value = value.strip()
        if value and value not in seen:
            seen.add(value)
            label = field.replace('uniprot_', '').replace('_', ' ')
            parts.append(label + ': ' + value)
    return '\n'.join(parts)


def prepare(base,output):
    base=Path(base).resolve(); output=Path(output).resolve()
    if output.exists() and any(output.iterdir()): raise ValueError('Use a new/empty output directory')
    source_report=json.loads((base/'alignment_report.json').read_text(encoding='utf-8'))
    if source_report['status']!='complete': raise ValueError('Source preparation is not complete')
    def verify(relative):
        if hash_file(base/relative)!=source_report['outputs'][relative]['sha256']:
            raise ValueError(f'Source file changed: {relative}')
    verify('network_gene_texts.jsonl.gz')
    output.mkdir(parents=True,exist_ok=True)
    report={'status':'running','categories':CATEGORIES,'category_fields':CATEGORY_FIELDS,'source_prepared':str(base),
        'source_report_sha256':hash_file(base/'alignment_report.json'),'script_sha256':hash_file(__file__),
        'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'networks':{}}
    try:
        genes=[]; pair_keys=[]; hashes=[]; gene_rows=[]; counts=collections.Counter(); by_key={}
        with gzip.open(base/'network_gene_texts.jsonl.gz','rt',encoding='utf-8') as f, \
                (output/'category_inputs.jsonl').open('w',encoding='utf-8') as target, \
                (output/'category_manifest.tsv').open('w',encoding='utf-8',newline='') as tf:
            writer=csv.writer(tf,delimiter='\t')
            writer.writerow(['embedding_row','gene_key','category_id','category','pair_key','text_sha256','characters'])
            for line in f:
                record=json.loads(line); key=record['tax_id']+':'+record['ncbi_gene_id']
                if key in by_key: raise ValueError('Duplicate gene key')
                by_key[key]=len(genes); genes.append(key); rows=[]
                for channel,field in enumerate(CATEGORIES):
                    text=category_text(record,field)
                    if not isinstance(text,str): raise ValueError(f'Expected string field: {field}')
                    if not text.strip(): rows.append(-1); continue
                    row=len(pair_keys); pair=key+'|'+field; digest=hash_text(text)
                    target.write(json.dumps(dict(embedding_row=row,gene_key=key,category_id=channel,
                        category=field,pair_key=pair,text=text,text_sha256=digest),ensure_ascii=False)+'\n')
                    writer.writerow([row,key,channel,field,pair,digest,len(text)])
                    pair_keys.append(pair); hashes.append(digest); rows.append(row); counts[field]+=1
                gene_rows.append(rows)
        gene_rows=np.asarray(gene_rows,dtype=np.int64).reshape(len(genes),len(CATEGORIES))
        np.save(output/'gene_keys.npy',np.asarray(genes,dtype=str))
        np.save(output/'pair_keys.npy',np.asarray(pair_keys,dtype=str))
        np.save(output/'text_sha256.npy',np.asarray(hashes,dtype=str))
        np.save(output/'gene_to_category_row.npy',gene_rows)
        np.save(output/'category_mask.npy',gene_rows>=0)
        for name in NETWORKS:
            metadata=source_report['networks'][name]
            names,current=network_identity(Path(metadata['path']))
            if current['node_order_sha256']!=metadata['node_order_sha256']: raise ValueError('H5 node order changed')
            relative=str(Path('networks')/name/'nodes.tsv'); verify(relative)
            with (base/relative).open(encoding='utf-8',newline='') as f: table=list(csv.DictReader(f,delimiter='\t'))
            n=len(table); array=np.full((n,len(CATEGORIES)),-1,dtype=np.int64); keys=[]
            if n!=len(names): raise ValueError('Node count mismatch')
            for i,r in enumerate(table):
                if int(r['node_index'])!=i or [r['input_ensembl'],r['input_symbol']]!=names[i]:
                    raise ValueError('Node table order differs from H5')
                keys.append(r['gene_key'])
                if r['gene_key'] in by_key: array[i]=gene_rows[by_key[r['gene_key']]]
            folder=output/'networks'/name; folder.mkdir(parents=True)
            np.save(folder/'node_to_category_row.npy',array)
            np.save(folder/'category_mask.npy',array>=0)
            np.save(folder/'gene_keys.npy',np.asarray(keys,dtype=str))
            report['networks'][name]={'path':metadata['path'],'node_count':n,
                'node_order_sha256':metadata['node_order_sha256'],
                'available_nodes_per_category':dict(zip(CATEGORIES,(array>=0).sum(0).tolist())),
                'nodes_with_any_category':int((array>=0).any(1).sum())}
        report.update(status='complete',genes=len(genes),channels=len(CATEGORIES),encoding_requests=len(pair_keys),
            genes_with_any_category=int((gene_rows>=0).any(1).sum()),
            available_genes_per_category={field:counts[field] for field in CATEGORIES})
        report['outputs']={str(p.relative_to(output)):{'sha256':hash_file(p),'bytes':p.stat().st_size} for p in sorted(output.rglob('*')) if p.is_file()}
    except Exception as exc:
        report.update(status='failed',error=repr(exc)); raise
    finally:
        (output/'category_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['genes','channels','encoding_requests','available_genes_per_category']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parent
    parser.add_argument('--prepared',type=Path,default=root/'ppi_alignment/human_six_ppi_clean_v2')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); prepare(args.prepared,args.output)
