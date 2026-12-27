"""Local text perturbations. Default is read-only preflight, not inference."""
import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

def units(text):
    # Exact continuous spans, never invented biomedical phrases.
    return [(m.start(), m.end(), m.group()) for m in re.finditer(r'[^.!?;\n]+[.!?;]?', text) if m.group().strip()]

def replace_span(text, start, end, replacement):
    if not 0 <= start < end <= len(text):
        raise ValueError('Invalid span')
    return text[:start] + replacement + text[end:]

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''): h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--run',action='store_true',help='Explicitly enable inference')
    p.add_argument('--network',choices=['CPDB','STRINGdb'],default='CPDB')
    p.add_argument('--gene',action='append',help='Exact test gene; repeatable. Required for inference.')
    p.add_argument('--output',type=Path)
    a=p.parse_args(); cfg=json.loads(Path(a.config).read_text(encoding='utf-8-sig'))
    import numpy as np
    root=Path(cfg['encoding_root'])
    project=Path(__file__).resolve().parents[1]
    cfg['text_code']=str(project/'preprocessing')
    report=json.loads((root/'embeddings/encoding_report.json').read_text(encoding='utf-8'))
    contract=report['contract']
    for filename,key in [('encode_category_text.py','encoder_script_sha256'),('load_local_encoder.py','loader_script_sha256')]:
        if digest(Path(cfg['text_code'])/filename)!=contract[key]: raise RuntimeError('Encoder source hash mismatch: '+filename)
    fold=Path(cfg['fold_dir'])
    contract['model_path']=cfg.get('encoder',contract['model_path'])
    if not (fold/'best.pt').is_file(): raise FileNotFoundError(fold)
    mapping=np.load(str(root/'prepared/networks'/a.network/'node_to_category_row.npy'))
    docs={}
    with (root/'prepared/category_inputs.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line); docs[int(r['embedding_row'])]=r
    assert mapping.ndim==2 and mapping.shape[1]==5
    for row in mapping.reshape(-1):
        if row>=0 and int(row) not in docs: raise RuntimeError('Missing raw document')
    print(json.dumps({'status':'preflight_pass','network':a.network,'nodes':len(mapping),'documents':len(docs),'fold':str(fold),'pooling':contract['pooling']},ensure_ascii=False))
    if not a.run:return
    if not a.gene or not a.output:p.error('--run requires --gene and a NEW --output directory')
    if a.output.exists():raise FileExistsError('Refusing to overwrite output')
    import torch
    sys.path.insert(0,str(project))
    from motag import build_model
    from motag.data import load_data
    from motag.training import seed_fold as set_seed
    sys.path.insert(0,cfg['text_code'])
    from encode_category_text import encode_documents
    from load_local_encoder import load_encoder
    from transformers import AutoTokenizer
    set_seed(cfg['seed']);device=cfg['device']
    payload=torch.load(str(fold/'best.pt'),map_location='cpu')
    model=build_model('pan_cancer').to(device);model.load_state_dict(payload['state_dict'],strict=True);model.eval()
    data=load_data(str(root/'augmented_h5'),a.network,'cnv',device,'actual',cfg['seed'])
    if len(data.names)!=len(mapping):raise RuntimeError('Node mapping mismatch')
    with np.load(str(fold/'splits.npz')) as split:
        test=set(map(int,split['test']))
        assert not test.intersection(map(int,split['train']))
        assert not test.intersection(map(int,split['val']))
    with torch.no_grad():base=model(data)[0].reshape(-1).detach().clone()
    with (fold/'test_predictions.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if abs(torch.sigmoid(base[int(r['node_index'])]).item()-float(r['probability']))>1e-5:raise RuntimeError('Baseline prediction mismatch')
    tokenizer=AutoTokenizer.from_pretrained(contract['model_path'],local_files_only=True,use_fast=True,trust_remote_code=False)
    encoder=load_encoder(contract['model_path']).to(device).eval()
    def encode(text, row):
        # Match historical document batching/padding and window microbatches.
        width=int(contract.get('documents_per_batch',16))
        begin=(row//width)*width
        end=min(begin+width,len(docs))
        batch=[docs[i]['text'] for i in range(begin,end)]
        batch[row-begin]=text
        return encode_documents(batch,tokenizer,encoder,contract['max_tokens'],int(contract.get('batch_size',4)),device)[0][row-begin]
    targets=[]
    for gene in a.gene:
        ids=[i for i,name in enumerate(data.names) if name==gene]
        if len(ids)!=1 or ids[0] not in test:raise ValueError('Gene must uniquely identify a test node: '+gene)
        targets.append(ids[0])
    # Validate all selected baselines before creating partial result output.
    for node in targets:
        for cat in range(3):
            if not bool(data.text_mask[node,cat]):continue
            doc=docs[int(mapping[node,cat])]
            if doc['category_id']!=cat:raise RuntimeError('Category mapping mismatch')
            vector=encode(doc['text'],int(mapping[node,cat]));original=data.text[node,cat].detach().cpu().numpy()
            if not np.allclose(vector,original,atol=cfg['embedding_atol'],rtol=1e-4):raise RuntimeError('Original re-encoding mismatch')
    a.output.mkdir(parents=True)
    (a.output/'run_manifest.json').write_text(json.dumps({'config':cfg,'genes':a.gene,'network':a.network,'checkpoint_sha256':digest(fold/'best.pt'),'encoding_contract':contract},ensure_ascii=False,indent=2),encoding='utf-8')
    fields=['network','gene','node_index','true_label','category','start','end','span','method','baseline_logit','perturbed_logit','delta_logit','baseline_probability','perturbed_probability','delta_probability']
    with (a.output/'perturbations.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for node in targets:
            for cat in range(3):
                if not bool(data.text_mask[node,cat]):continue
                doc=docs[int(mapping[node,cat])];text=doc['text']
                spans=units(text)
                # Optional user-curated exact spans support phrase/complete GO units.
                if cfg.get('spans_file'):
                    custom=json.loads(Path(cfg['spans_file']).read_text(encoding='utf-8'))
                    spans=[(x['start'],x['end'],text[x['start']:x['end']]) for x in custom if x['gene']==data.names[node] and x['category']==doc['category']]
                for start,end,span in spans:
                    for method in ('mask','delete'):
                        token_count=len(tokenizer(span,add_special_tokens=False)['input_ids'])
                        altered=replace_span(text,start,end,' '.join([tokenizer.mask_token]*token_count) if method=='mask' else '')
                        old=data.text[node,cat].clone();oldmask=data.text_mask[node,cat].clone()
                        try:
                            if altered.strip():data.text[node,cat]=torch.as_tensor(encode(altered,int(mapping[node,cat])),device=device)
                            else:data.text[node,cat].zero_();data.text_mask[node,cat]=False
                            with torch.no_grad():z=model(data)[0].reshape(-1)[node].item()
                        finally:data.text[node,cat]=old;data.text_mask[node,cat]=oldmask
                        b=base[node].item();bp=torch.sigmoid(base[node]).item();pp=torch.sigmoid(torch.tensor(z)).item()
                        writer.writerow(dict(zip(fields,[a.network,data.names[node],node,int(data.y[node].item()),doc['category'],start,end,span,method,b,z,b-z,bp,pp,bp-pp])));f.flush()

if __name__=='__main__':main()

