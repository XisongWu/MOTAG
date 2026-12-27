"""Fixed-checkpoint text interventions and phrase-level statistics."""
from types import SimpleNamespace
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr


@torch.no_grad()
def category_effects(model, data, nodes):
    """Remove each active category graph-wide. Return full minus ablated probabilities."""
    model.eval()
    graph = SimpleNamespace(x=data.x, adj=data.adj, text=data.text, text_mask=data.text_mask)
    ids = torch.as_tensor(nodes, dtype=torch.long, device=data.x.device)
    def score():
        return model(graph)[0][ids].sigmoid().cpu().numpy()
    full = score()
    delta = []
    for index in range(3):
        graph.text_mask = data.text_mask.clone()
        graph.text_mask[:, index] = False
        delta.append(full - score())
    return full, np.stack(delta, axis=1)


def phrase_tables(root):
    features, genes = [], []
    for network in ('CPDB','STRINGdb'):
        folders = [Path(root)/(network+'_top20_seed%d'%s) for s in (42,43,44)]
        names = [sorted(p.name for p in f.glob('*_shap.json')) for f in folders]
        if not names[0] or names[0]!=names[1] or names[0]!=names[2]:
            raise ValueError('Unpaired phrase results')
        for filename in names[0]:
            objs = [json.loads((f/filename).read_text(encoding='utf8')) for f in folders]
            gene, terms = objs[0]['gene'], objs[0]['features']
            samples = [o['seeds'][0] for o in objs]
            if any(o['gene']!=gene or o['features']!=terms or len(o['seeds'])!=1 for o in objs):
                raise ValueError('Feature order changed')
            if [s['seed'] for s in samples]!=[42,43,44] or any(s['permutations']!=128 for s in samples):
                raise ValueError('Unexpected permutation settings')
            arr = np.array([s['phi'] for s in samples])
            gain = np.array([s['full_logit']-s['reference_logit'] for s in samples])
            if arr.shape!=(3,len(terms)) or not np.allclose(arr.sum(1),gain,atol=1e-5):
                raise ValueError('Shapley efficiency check failed')
            mean = arr.mean(0)
            top = np.argsort(-abs(mean),kind='stable')[:10]
            same = (arr>0).all(0)|(arr<0).all(0)
            sets = [set(np.argsort(-abs(a))[:10]) for a in arr]
            rho = [spearmanr(a,b)[0] for a,b in combinations(arr,2)]
            jac = [len(a&b)/len(a|b) for a,b in combinations(sets,2)]
            genes.append([network,gene,len(terms),same.sum(),same.mean(),min(rho),
                          np.median(rho),np.median(jac),gain.mean()])
            for j,t in enumerate(terms):
                features.append([network,gene,t['category'],t['phrase'],*arr[:,j],mean[j],
                                 min(arr[:,j]),max(arr[:,j]),same[j],int(j in top)])
    return (pd.DataFrame(features,columns='network gene category phrase shap_seed42 shap_seed43 shap_seed44 mean_shap min_shap max_shap same_sign_all_seeds top10_by_mean_abs'.split()),
            pd.DataFrame(genes,columns='network gene features same_sign_count same_sign_fraction pairwise_rho_min pairwise_rho_median top10_jaccard_median full_minus_reference_logit'.split()))


def perturbation_pairs(df):
    cols = ['network','gene','node_index','category','start','end','span']
    if not np.allclose(df.baseline_logit-df.perturbed_logit,df.delta_logit,atol=1e-6):
        raise ValueError('Inconsistent logit effects')
    pairs = df.pivot(index=cols, columns='method',values='delta_logit')
    if set(pairs.columns)!={'mask','delete'} or pairs.isna().any().any():
        raise ValueError('Missing perturbation partner')
    return pairs.reset_index()
