"""Strict BERT checkpoint loader compatible with torch 1.8 / transformers 4.46."""
from pathlib import Path
import torch

def load_encoder(path):
    from transformers import AutoConfig,AutoModel
    path=Path(path)
    # transformers 4.46's from_pretrained assumes nn.utils.parametrizations,
    # absent in torch 1.8. Do not patch torch or upgrade the research environment.
    if hasattr(torch.nn.utils,'parametrizations'):
        return AutoModel.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    config=AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    if config.model_type!='bert': raise ValueError('Old-torch compatibility loader supports BERT only')
    safe=path/'model.safetensors'; binary=path/'pytorch_model.bin'
    if safe.exists():
        from safetensors.torch import load_file
        state=load_file(str(safe),device='cpu')
    elif binary.exists():
        state=torch.load(str(binary),map_location='cpu')
    else: raise ValueError('Need local unsharded BERT weights')
    model=AutoModel.from_config(config,trust_remote_code=False)
    expected=set(model.state_dict()); selected={}; ignored=[]
    for key,value in state.items():
        mapped=key[5:] if key.startswith('bert.') else key
        mapped=mapped.replace('.gamma','.weight').replace('.beta','.bias')
        if mapped in expected:
            if mapped in selected: raise ValueError('Duplicate checkpoint key')
            selected[mapped]=value
        elif key.startswith('cls.') or mapped in ('embeddings.position_ids','embeddings.token_type_ids'):
            ignored.append(key)
        else: raise ValueError('Unexpected BERT checkpoint key: '+key)
    model.load_state_dict(selected,strict=True)
    model.eval()
    return model
