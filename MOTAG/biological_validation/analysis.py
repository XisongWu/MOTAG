"""Paper-specific candidate ranking and external evidence summaries."""
from functools import reduce
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom, hypergeom, t

NETWORKS = ('CPDB','STRINGdb','IREF_2015','IREF','MULTINET','PCNET')


def rank_candidates(scores, cgc, positives_only=False):
    excluded = set(cgc)
    for frame in scores.values():
        labeled = frame.benchmark_label.eq(1) if positives_only else frame.benchmark_label.ge(0)
        excluded.update(frame.loc[labeled,'gene'])
    rows = []
    for network in NETWORKS:
        d = scores[network].copy()
        if positives_only:
            mask = d.benchmark_label.ne(1)
        else:
            mask = d.benchmark_label.eq(-1)
        d = d[mask & ~d.gene.isin(excluded)].copy()
        p = d[['probability_fold_%02d'%j for j in range(1,6)]]
        if not np.isfinite(p.to_numpy()).all() or not p.apply(lambda x:x.between(0,1)).all().all():
            raise ValueError('Invalid five-fold probabilities')
        d['mean_score'], d['fold_sd'] = p.mean(axis=1), p.std(axis=1,ddof=1)
        d = d.sort_values(['mean_score','fold_sd','gene'],ascending=[False,True,True]).head(100)
        if len(d)!=100 or not d.gene.is_unique:
            raise ValueError('Incomplete top 100 or duplicate symbol')
        d['network'],d['rank'] = network,np.arange(1,101)
        rows.append(d[['network','rank','gene','mean_score','fold_sd']])
    return pd.concat(rows,ignore_index=True)


def stable_candidates(folder):
    ranks = {}
    for net in NETWORKS[:2]:
        for seed in (42,2026,3407):
            run = pd.read_csv(Path(folder)/('ranking_seed%d_%s_F.csv.gz'%(seed,net)))
            top = run[run['rank']<=100]
            if len(top)!=100 or not top.gene.is_unique or set(top['rank'])!=set(range(1,101)):
                raise ValueError('Unexpected ranking')
            ranks[net+'_'+str(seed)] = top.set_index('gene')['rank']
    d = pd.DataFrame(ranks).dropna()
    d['median_rank'] = d.median(axis=1)
    return d.rename_axis('gene').reset_index().sort_values(['median_rank','gene'])


def bh(values):
    p = np.asarray(values,dtype=float)
    if not np.isfinite(p).all() or np.any((p < -1e-12)|(p > 1+1e-12)):
        raise ValueError('Invalid p values')
    p = np.clip(p,0,1)
    order = np.argsort(p)
    ordered = p[order]*len(p)/np.arange(1,len(p)+1)
    result = np.empty_like(p)
    result[order] = np.minimum(1,np.minimum.accumulate(ordered[::-1])[::-1])
    return result


def enrichment(strata, hits):
    """Each stratum supplies (candidate count, weighted background hit probability)."""
    dist = np.ones(1)
    for n,p in strata:
        if not 0<=p<=1 or n<0:
            raise ValueError('Invalid background stratum')
        dist = np.convolve(dist,binom.pmf(np.arange(n+1),n,p))
    if not 0<=hits<len(dist):
        raise ValueError('Invalid hit count')
    upper = dist[hits:].sum()
    return float(dist@np.arange(len(dist))),float(upper),float(min(1,2*min(upper,dist[:hits+1].sum())))


def catalogue_delta(intogen, bailey):
    out = []
    for d,resource,label in [(intogen,'all','IntOGen'),(intogen,'restricted','IntOGen restricted'),
                              (bailey,'Bailey','Bailey et al.')]:
        table = d[d.resource==resource].pivot(index=['network','seed'],columns='group',values='hits')
        out.append((table.F-table.B).rename(label))
    return pd.concat(out,axis=1).reset_index()


def paired_cells(effects):
    d = effects.copy()
    keys = ['cancer','cell_class','patient','gene']
    if d.duplicated(keys).any() or (d[['cpm_nonmalignant','cpm_malignant']]<0).any().any():
        raise ValueError('Invalid patient pairs')
    d['effect'] = np.log2((1+d.cpm_nonmalignant)/(1+d.cpm_malignant))
    return d.groupby(['cancer','cell_class','gene','split']).effect.agg(['mean','count']).reset_index()


def disease_tests(table):
    d = table.copy()
    draw = d['group'].astype(str).map({'298':298,'31':31,'31in298':31})
    d['p'] = hypergeom.sf(d.hits-1,d.universe,d['size'],draw)
    d['q'] = d.groupby(['group','db']).p.transform(bh)
    return d


def expression_hc3(expression, response, design):
    """One drug and complete cases. Include intercept and nuisance indicators in design."""
    x = np.asarray(expression,dtype=float).reshape(len(response),-1)
    z = np.asarray(design,dtype=float)
    y = np.asarray(response,dtype=float)
    x = (x-x.mean(0))/np.maximum(x.std(0,ddof=1),1e-12)
    u,s,_ = np.linalg.svd(z,full_matrices=False)
    q = u[:,s>max(z.shape)*np.finfo(float).eps*s[0]]
    df = len(y)-q.shape[1]-1
    if len(y)<50 or df<20:
        raise ValueError('Insufficient complete cases')
    x -= q@(q.T@x)
    y = y-q@(q.T@y)
    ss = (x*x).sum(0)
    if np.any(ss<1e-8):
        raise ValueError('Degenerate predictor')
    beta = y@x/ss
    lev = (q*q).sum(1)[:,None]+x*x/ss
    if lev.max()>=1-1e-8:
        raise ValueError('Excessive leverage')
    se = np.sqrt(((x*(y[:,None]-x*beta)/(1-lev))**2).sum(0))/ss
    return beta,se,2*t.sf(abs(beta/np.maximum(se,1e-20)),df)

