"""Target-node fixed-token functional phrase Shapley analysis."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import torch
from phrase_core import permutation_shap

def run_context(a,cfg,contract,docs,mapping,targets,data,model,base,tokenizer,encoder,encode,digest):
    review=Path(cfg['phrase_review_dir'])/(a.network+'_phrase_review.csv')
    records=list(csv.DictReader(review.open(encoding='utf-8-sig')))
    allowed={'yes','no','pending'}
    if any(r['approved'] not in allowed for r in records):raise ValueError('approved must be yes/no/pending')
    selected=[r for r in records if r['gene'] in a.gene]
    if any(r['approved']=='pending' for r in selected):raise ValueError('Review selected genes first: set every candidate approved=yes or no')
    from resume_shap_helpers import check_manifest,load_seeds
    a.output.mkdir(parents=True,exist_ok=a.resume)
    manifest={'config':cfg,'network':a.network,'genes':a.gene,'phrase_review_sha256':digest(review),'definition':'Conditional Shapley of approved phrases, other text fixed; fixed token MASK baseline'}
    if a.resume:
        check_manifest(json.loads((a.output/'run_manifest.json').read_text(encoding='utf-8')),manifest)
    else:
        (a.output/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    for node in targets:
        gene=data.names[node];gr=[r for r in selected if r['gene']==gene and r['approved']=='yes']
        features={}
        for r in gr:
            cat=('ncbi_summary','go_bp','go_mf').index(r['category']);row=int(mapping[node,cat]);text=docs[row]['text'];start,end=int(r['start']),int(r['end'])
            if int(r['node_index'])!=node or int(r['embedding_row'])!=row:raise ValueError('Node or document mismatch')
            if hashlib.sha256(text.encode()).hexdigest()!=r['text_sha256'] or text[start:end]!=r['phrase']:raise ValueError('Text/offset mismatch')
            import re
            if not 3<=len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*",r['phrase']))<=5:raise ValueError('Approved phrase must have 3-5 words')
            key=(cat,r['phrase'].lower());features.setdefault(key,[]).append((start,end))
        keys=sorted(features)
        if not keys:
            (a.output/(gene+'_skipped.json')).write_text(json.dumps({'reason':'No approved features'}));continue
        for cat in range(3):
            spans=sorted((s,e) for key in keys if key[0]==cat for s,e in features[key])
            if any(b>c for (aa,b),(c,d) in zip(spans,spans[1:])):raise ValueError('Overlapping approved spans')
        feature_metadata=[{'category':('ncbi_summary','go_bp','go_mf')[k[0]],'phrase':k[1],'occurrences':[list(pair) for pair in features[k]]} for k in keys]
        results=load_seeds(a.output/(gene+'_shap.json'),gene,feature_metadata,cfg) if a.resume else []
        finished={r['seed'] for r in results}
        if finished==set(cfg['shap_seeds']):
            print(gene,'already complete; skipped',flush=True);continue
        originals=data.text[node].clone();encoded={};token_positions={}
        for cat in sorted(set(k[0] for k in keys)):
            row=int(mapping[node,cat]);text=docs[row]['text'];width=int(contract.get('documents_per_batch',16));begin=row//width*width
            texts=[docs[i]['text'] for i in range(begin,min(begin+width,len(docs)))]
            enc=tokenizer(texts,add_special_tokens=True,truncation=True,max_length=contract['max_tokens'],stride=0,return_overflowing_tokens=True,return_special_tokens_mask=True,return_offsets_mapping=True,padding=True,return_tensors='pt')
            encoded[cat]=(enc,row-begin)
            for j,key in enumerate(keys):
                if key[0]!=cat:continue
                positions=[]
                for wi,docid in enumerate(enc['overflow_to_sample_mapping'].tolist()):
                    if docid!=row-begin:continue
                    for ti,(left,right) in enumerate(enc['offset_mapping'][wi].tolist()):
                        if right<=left:continue
                        for s,e in features[key]:
                            if left<e and right>s:
                                if left<s or right>e:raise ValueError('Phrase boundary splits token')
                                positions.append((wi,ti));break
                if not positions:raise ValueError('Feature has no encoded tokens')
                token_positions[j]=positions
        def evaluate(bits):
            try:
                for cat,(enc,localid) in encoded.items():
                    if all(bits[j] for j,k in enumerate(keys) if k[0]==cat):data.text[node,cat]=originals[cat];continue
                    ids=enc['input_ids'].clone()
                    for j,key in enumerate(keys):
                        if key[0]==cat and not bits[j]:
                            for wi,ti in token_positions[j]:ids[wi,ti]=tokenizer.mask_token_id
                    total=None;count=0
                    with torch.no_grad():
                        for start in range(0,len(ids),int(contract.get('batch_size',4))):
                            end=start+int(contract.get('batch_size',4));inputs={k:(ids if k=='input_ids' else enc[k])[start:end].to(cfg['device']) for k in ('input_ids','attention_mask','token_type_ids') if k in enc}
                            hidden=encoder(**inputs).last_hidden_state.float()
                            keep=(enc['attention_mask'][start:end].bool() & ~enc['special_tokens_mask'][start:end].bool()).to(cfg['device'])
                            for wi in range(len(hidden)):
                                if int(enc['overflow_to_sample_mapping'][start+wi])==localid:
                                    value=(hidden[wi]*keep[wi].unsqueeze(-1)).sum(0);total=value if total is None else total+value;count+=int(keep[wi].sum())
                        data.text[node,cat]=torch.nn.functional.normalize(total/count,p=2,dim=0)
                with torch.no_grad():return model(data)[0].reshape(-1)[node].item()
            finally:data.text[node]=originals
        for seed in cfg['shap_seeds']:
            if seed in finished:
                print(gene,'seed',seed,'already complete; skipped',flush=True);continue
            result=permutation_shap(evaluate,len(keys),cfg['permutations'],seed)
            if abs(result['full_logit']-base[node].item())>1e-5:raise RuntimeError('Full coalition baseline mismatch')
            if abs(result['efficiency_residual'])>1e-5:raise RuntimeError('Shapley efficiency check failed')
            results.append(result)
            payload={'gene':gene,'features':[{'category':('ncbi_summary','go_bp','go_mf')[k[0]],'phrase':k[1],'occurrences':features[k]} for k in keys],'seeds':results}
            tmp=a.output/(gene+'.tmp');tmp.write_text(json.dumps(payload,indent=2),encoding='utf-8');tmp.replace(a.output/(gene+'_shap.json'))
            print(gene,'seed',seed,'evaluations',result['model_evaluations'],flush=True)
