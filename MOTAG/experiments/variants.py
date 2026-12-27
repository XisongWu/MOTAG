"""Interventions applied before initialization, once per five-fold job."""
import json
from pathlib import Path
import h5py
import torch
from motag import Net, profiles, build_model
from .text_permutation import permute_core_text

CHANNELS = json.loads(Path(__file__).with_name('channels.json').read_text())['sets']


def indices(names, width):
    selected = set(CHANNELS[str(width)])
    result = []
    for offset, prefix in enumerate(('MF','METH','GE')):
        block = {}
        for i in range(offset*16, (offset+1)*16):
            group, cancer = names[i].strip().upper().split(':',1)
            if group.strip()!=prefix:
                raise ValueError('Unexpected omics order')
            block[cancer.strip()] = i
        if len(block)!=16 or not selected.issubset(block):
            raise ValueError('Missing or duplicated channels')
        result.extend(i for name,i in block.items() if name in selected)
    return result


def transform(data, job):
    width, seed = job['width'], job['shuffle']
    if seed is not None:
        text, mask, _ = permute_core_text(data.text.cpu().numpy(),data.text_mask.cpu().numpy(),seed)
        data.text = torch.from_numpy(text).to(data.x.device)
        data.text_mask = torch.from_numpy(mask).to(data.x.device)
        return build_model, dict(shuffle_seed=seed)
    if width == 16 or job['profile']=='cancer_specific':
        return build_model, None
    if width == 1:
        cols = [0,1,2]
    else:
        with h5py.File(data.path,'r') as h:
            cols = indices(h['feature_names'].asstr()[:],width)
    data.x = data.x[:,cols]
    data.omics_dim = width

    def factory(profile):
        if profile != 'pan_cancer':
            raise ValueError(profile)
        cfg = profiles()[profile]
        cfg['kwargs']['omics_dim'] = width
        model = Net(**cfg['kwargs'])
        model.semantic_edge_gate.memory_efficient = cfg['edge_checkpointing']
        return model
    return factory, dict(width=width,columns=cols)


