"""Monte Carlo permutation Shapley estimator; no shap package or upgrades needed."""
import numpy as np

def permutation_shap(value, dimension, permutations=128, seed=42):
    if dimension<1 or permutations<2 or permutations%2:
        raise ValueError('Need features and an even number of permutations >=2')
    rng=np.random.RandomState(seed);cache={};increments=[];checkpoints=[]
    def score(bits):
        key=tuple(bits)
        if key not in cache:cache[key]=float(value(key))
        if not np.isfinite(cache[key]):raise ValueError('Nonfinite model score')
        return cache[key]
    zero=score([0]*dimension);full=score([1]*dimension)
    for repeat in range(permutations//2):
        order=rng.permutation(dimension)
        for seq in (order,order[::-1]):
            bits=[0]*dimension;before=zero;contrib=np.zeros(dimension)
            for j in seq:
                bits[int(j)]=1;after=score(bits);contrib[j]=after-before;before=after
            increments.append(contrib)
        if len(increments) in (16,32,64,128,256,512) or len(increments)==permutations:
            checkpoints.append({'permutations':len(increments),'phi':np.mean(increments,axis=0).tolist()})
    samples=np.asarray(increments);phi=samples.mean(0)
    # Pair forward/reverse orders: one pair is the sampling uncertainty unit.
    paired=samples.reshape(-1,2,dimension).mean(1)
    se=paired.std(0,ddof=1)/np.sqrt(len(paired)) if len(paired)>1 else np.full(dimension,np.nan)
    return {'phi':phi.tolist(),'pair_sampling_se':se.tolist(),'full_logit':full,'reference_logit':zero,
            'efficiency_residual':float(phi.sum()-(full-zero)),'model_evaluations':len(cache),
            'checkpoints':checkpoints,'seed':seed,'permutations':permutations}

def apply_mask(ids, offsets, spans, enabled, mask_id):
    """Mask fixed token positions. Reject tokens straddling a phrase boundary."""
    result=list(ids)
    for (start,end),keep in zip(spans,enabled):
        if keep:continue
        for i,(left,right) in enumerate(offsets):
            if right<=left:continue
            if left<end and right>start:
                if left<start or right>end:raise ValueError('Phrase splits a tokenizer token')
                result[i]=mask_id
    return result
