"""Compute paired contrasts in AUPRC units from complete five-fold reports."""
from statistics import mean, stdev


def contrasts(values, design):
    rows = []
    def emit(suite, dataset, condition, seed, score):
        rows.append(dict(suite=suite,dataset=dataset,condition=condition,seed=seed,AUPRC_units=score))
    for n in design['paired']:
        ref = 'pan_cancer-'+n+'-s42'
        if ref in values:
            for p in design['ablation']:
                key = p+'-'+n+'-s42'
                if key in values:
                    emit('ablation',n,'full_minus_'+p,42,values[ref]-values[key])
            for s in design['shuffle']:
                key = ref+'-perm'+str(s)
                if key in values:
                    emit('permutation',n,'actual_minus_shuffle_'+str(s),42,values[ref]-values[key])
        for seed in design['seeds']:
            keys = [design['factorial'][g]+'-'+n+'-s'+str(seed) for g in 'FNEB']
            if all(k in values for k in keys):
                f,node,edge,both_off = [values[k] for k in keys]
                for label,x in [('F_minus_B',f-both_off),('N_minus_B',node-both_off),
                                ('E_minus_B',edge-both_off),('F_minus_N',f-node),('F_minus_E',f-edge),
                                ('N_minus_E',node-edge),('interaction',f-node-edge+both_off)]:
                    emit('factorial',n,label,seed,x)
    for k in design['widths']:
        keys = ['pan_cancer-'+n+'-s42'+('' if k==16 else '-k'+str(k)) for n in design['networks']]
        if all(key in values for key in keys):
            emit('sensitivity','six_network_macro','k'+str(k),42,mean(values[key] for key in keys))
    for mode in design['modalities']:
        keys = [mode+'-CPDB-s'+str(seed) for seed in design['seeds']]
        if all(k in values for k in keys):
            a = [values[k] for k in keys]
            emit('modality','CPDB',mode+'_mean','all',mean(a))
            emit('modality','CPDB',mode+'_sd','all',stdev(a))
    for n in design['paired']:
        for c in design['cancers']:
            key = 'pan_cancer-'+n+'_'+c+'-s42'
            if key in values and key+'-k1' in values:
                emit('scope',n,c,42,values[key]-values[key+'-k1'])
    return rows

