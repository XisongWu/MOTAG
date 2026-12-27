"""Encode independent category texts with a LOCAL Hugging Face BERT-style encoder.

No automatic download or fine-tuning. All overflow windows are retained; only
within-document content-token means are pooled, then L2-normalized.
"""
import argparse
import datetime
import json
from pathlib import Path
import numpy as np
import torch
from prepare_ppi_gene_text import hash_file


def encode_documents(texts,tokenizer,model,max_tokens,batch_size,device):
    encoded=tokenizer(texts,add_special_tokens=True,truncation=True,max_length=max_tokens,
        stride=0,return_overflowing_tokens=True,return_special_tokens_mask=True,
        padding=True,return_tensors='pt')
    mapping=encoded['overflow_to_sample_mapping']
    if mapping.ndim!=1: raise ValueError('Fast tokenizer overflow mapping is required')
    sums=None; counts=torch.zeros(len(texts),dtype=torch.float32,device=device)
    with torch.no_grad():
        for start in range(0,len(mapping),batch_size):
            end=start+batch_size
            model_inputs={k:v[start:end].to(device) for k,v in encoded.items() if k in ('input_ids','attention_mask','token_type_ids')}
            output=model(**model_inputs)
            hidden=output.last_hidden_state.float()
            keep=(encoded['attention_mask'][start:end].bool() & ~encoded['special_tokens_mask'][start:end].bool()).to(device)
            ids=mapping[start:end].to(device)
            token_sums=(hidden*keep.unsqueeze(-1)).sum(1)
            token_counts=keep.sum(1).float()
            if sums is None: sums=torch.zeros((len(texts),hidden.shape[-1]),dtype=torch.float32,device=device)
            sums.index_add_(0,ids,token_sums)
            counts.index_add_(0,ids,token_counts)
    if sums is None or torch.any(counts<=0): raise ValueError('A nonempty text produced no content tokens')
    means=sums/counts.unsqueeze(-1)
    if not torch.isfinite(means).all() or torch.any(torch.norm(means,p=2,dim=-1)==0):
        raise ValueError('Invalid/zero encoder vector')
    vectors=torch.nn.functional.normalize(means,p=2,dim=-1).cpu().numpy()
    return vectors,counts.cpu().numpy().astype(np.int64)


def save_report(path,report):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--model-path',type=Path,required=True,help='Existing local BERT/RoBERTa-style encoder directory')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-tokens',type=int,default=512)
    parser.add_argument('--batch-size',type=int,default=16,help='Number of overflow windows per model forward')
    parser.add_argument('--documents-per-batch',type=int,default=16)
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if min(args.batch_size,args.documents_per_batch,args.max_tokens)<1: parser.error('Sizes must be positive')
    if not args.model_path.is_dir(): parser.error('Provide an existing local model directory; no model is downloaded')
    try:
        import transformers
        from transformers import AutoModel,AutoTokenizer
    except ImportError as e:
        raise SystemExit('Install transformers and a compatible local encoder first; see CATEGORY_ENCODING_USAGE.md') from e
    prepared=args.prepared.resolve(); out=args.output.resolve(); report_path=out/'encoding_report.json'
    prep=json.loads((prepared/'category_report.json').read_text(encoding='utf-8'))
    if prep['status']!='complete': raise ValueError('Category preparation incomplete')
    for name in ('category_inputs.jsonl','pair_keys.npy','text_sha256.npy'):
        if hash_file(prepared/name)!=prep['outputs'][name]['sha256']: raise ValueError('Prepared input modified: '+name)
    if out.exists() and any(out.iterdir()) and not args.resume: raise ValueError('Output is not empty; use --resume or a new directory')
    if args.resume and not report_path.is_file(): raise ValueError('No resumable report')
    tokenizer=AutoTokenizer.from_pretrained(args.model_path,local_files_only=True,trust_remote_code=False,use_fast=True)
    from load_local_encoder import load_encoder
    model=load_encoder(args.model_path)
    if not tokenizer.is_fast: raise ValueError('A fast tokenizer with overflow mapping is required')
    if getattr(model.config,'is_decoder',False) or getattr(model.config,'is_encoder_decoder',False):
        raise ValueError('Use a BERT-style encoder, not a causal or encoder-decoder language model')
    limits=[int(v) for v in (getattr(tokenizer,'model_max_length',0),getattr(model.config,'max_position_embeddings',0)) if isinstance(v,(int,float)) and 0<v<1000000]
    if limits and args.max_tokens>min(limits): raise ValueError('max-tokens exceeds the local model/tokenizer limit')
    if args.max_tokens<=tokenizer.num_special_tokens_to_add(pair=False): raise ValueError('No room for content tokens')
    model.eval().to(args.device)
    k=prep['encoding_requests']; d=int(model.config.hidden_size)
    model_files={str(p.relative_to(args.model_path)):hash_file(p) for p in sorted(args.model_path.rglob('*'))
        if p.is_file() and (p.suffix in ('.json','.txt','.safetensors','.model') or p.name.startswith('pytorch_model') and p.suffix=='.bin')}
    contract={'prepared_report_sha256':hash_file(prepared/'category_report.json'),'model_path':str(args.model_path.resolve()),
        'model_files_sha256':model_files,'max_tokens':args.max_tokens,'dimension':d,'rows':k,
        'pooling':'content-token-weighted mean across ALL nonoverlapping windows; final L2 normalization',
        'transformers_version':transformers.__version__,'torch_version':torch.__version__,
        'encoder_script_sha256':hash_file(__file__),'loader_script_sha256':hash_file(Path(__file__).parent/'load_local_encoder.py'),
        'device':args.device,'batch_size':args.batch_size,'documents_per_batch':args.documents_per_batch}
    if args.resume:
        report=json.loads(report_path.read_text(encoding='utf-8'))
        if report['contract']!=contract: raise ValueError('Resume model/input/config differs from original run')
        if report['status']=='complete': print('Already complete'); return
        start_row=report['completed_rows']
        matrix=np.load(out/'embeddings.npy',mmap_mode='r+',allow_pickle=False)
        token_counts=np.load(out/'token_counts.npy',mmap_mode='r+',allow_pickle=False)
        if matrix.shape!=(k,d) or matrix.dtype!=np.float32 or token_counts.shape!=(k,): raise ValueError('Invalid checkpoint shapes')
    else:
        out.mkdir(parents=True,exist_ok=True); start_row=0
        report={'status':'running','contract':contract,'completed_rows':0,'categories':prep['categories'],
            'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        matrix=np.lib.format.open_memmap(out/'embeddings.npy',mode='w+',dtype=np.float32,shape=(k,d))
        token_counts=np.lib.format.open_memmap(out/'token_counts.npy',mode='w+',dtype=np.int64,shape=(k,))
        for name in ('pair_keys.npy','text_sha256.npy'): np.save(out/name,np.load(prepared/name,allow_pickle=False))
    expected_keys=np.load(prepared/'pair_keys.npy',allow_pickle=False)
    expected_hashes=np.load(prepared/'text_sha256.npy',allow_pickle=False)
    save_report(report_path,report)
    def process(batch):
        begin=batch[0]['embedding_row']; finish=begin+len(batch)
        from prepare_ppi_gene_text import hash_text
        for j,r in enumerate(batch,begin):
            if r['embedding_row']!=j or r['pair_key']!=expected_keys[j] or hash_text(r['text'])!=expected_hashes[j]:
                raise ValueError('Input key/text/order mismatch')
        values,counts=encode_documents([r['text'] for r in batch],tokenizer,model,args.max_tokens,args.batch_size,args.device)
        if values.shape!=(len(batch),d): raise ValueError('Encoder dimension mismatch')
        matrix[begin:finish]=values; token_counts[begin:finish]=counts
        matrix.flush(); token_counts.flush(); report['completed_rows']=finish
        save_report(report_path,report)
        if begin//1000!=finish//1000: print(f'Encoded {finish}/{k} category texts',flush=True)
    try:
        batch=[]
        with (prepared/'category_inputs.jsonl').open(encoding='utf-8') as f:
            for i,line in enumerate(f):
                if i<start_row: continue
                batch.append(json.loads(line))
                if len(batch)>=args.documents_per_batch: process(batch); batch=[]
        if batch: process(batch)
        if report['completed_rows']!=k: raise ValueError('Incomplete request stream')
        report.update(status='complete',finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        report['outputs']={name:hash_file(out/name) for name in ('embeddings.npy','token_counts.npy','pair_keys.npy','text_sha256.npy')}
    except BaseException as e:
        report.update(status='interrupted' if isinstance(e,KeyboardInterrupt) else 'failed',error=repr(e)); raise
    finally:
        matrix.flush(); token_counts.flush(); save_report(report_path,report)
    print('Complete:',out)


if __name__=='__main__': main()
