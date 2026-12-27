"""Rebuild analysis tables from archived intermediate files."""
import argparse
import json
from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr
from interpretation.effects import phrase_tables, perturbation_pairs
from biological_validation.analysis import (NETWORKS,rank_candidates,stable_candidates,
    catalogue_delta,paired_cells,bh,disease_tests)


def matched_units(features, review, perturbations):
    mask = perturbations.query("method=='mask'").reset_index()
    spans = review.query("approved=='yes'").copy()
    spans['phrase'] = spans.phrase.str.lower()
    hit = spans.merge(features.query("network=='CPDB'"),on=['gene','category','phrase'])
    hit = hit.merge(mask,on=['gene','category'])
    hit = hit[(hit.start_x>=hit.start_y)&(hit.end_x<=hit.end_y)]
    return hit.groupby('index')[['mean_shap','shap_seed42']].sum().join(
        mask.set_index('index')[['delta_logit','gene','category','span']]).reset_index()


def run(config, output):
    output.mkdir(parents=True,exist_ok=False)
    def read(key):
        return pd.read_csv(config[key])
    def save(name,df):
        df.to_csv(output/(name+'.csv'),index=False)
    if 'shap' in config:
        f,g = phrase_tables(config['shap'])
        save('S9',f)
        save('S10',g)
        if 'perturbations' in config:
            h = read('perturbations')
            save('paired_units',perturbation_pairs(h))
            m = matched_units(f,read('review'),h)
            save('matched_units',m)
            save('agreement',pd.DataFrame([dict(n=len(m),same_sign=int((m.mean_shap*m.delta_logit>0).sum()),
                spearman=spearmanr(m.mean_shap,m.delta_logit)[0])]))
    if 'scores' in config:
        scores = {n:pd.read_csv(Path(config['scores'])/(n+'_fivefold_scores.csv')) for n in NETWORKS}
        top = rank_candidates(scores,read('cgc')['Gene Symbol'].dropna())
        save('top100',top)
        save('recurrence',top.groupby('gene').network.nunique().rename('networks').reset_index())
    if 'rankings' in config:
        save('stable',stable_candidates(config['rankings']))
    if 'intogen' in config:
        save('S11',catalogue_delta(read('intogen'),read('bailey')))
    if 'cells' in config:
        save('cell_preferences',paired_cells(read('cells')))
    if 'ctd' in config:
        save('disease_tests',disease_tests(read('ctd')))
    for key,p,q in [('pathways','p','q_joint'),('gdsc','p','q'),('depmap','validation_p','validation_q')]:
        if key in config:
            d = read(key)
            mask = d.testable if key=='depmap' else d.index==d.index
            d[q] = float('nan')
            d.loc[mask,q] = bh(d.loc[mask,p])
            save(key,d)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a = parser.parse_args()
    cfg = json.loads(a.config.read_text(encoding='utf-8-sig'))
    run({k:a.config.resolve().parent/v for k,v in cfg.items()},a.output)
