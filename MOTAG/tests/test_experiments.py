"""Dry tests. No optimizer or external model code is invoked."""
import sys
from pathlib import Path
import numpy as np
import torch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_experiments import plan, DESIGN
from experiments.variants import transform, CHANNELS, indices
from experiments.contrasts import contrasts
from motag import profiles


def test_design():
    jobs=plan()
    assert len(jobs)==163
    assert all(j['profile'] in profiles() for j in jobs.values())
    for suite,expected in dict(reference=21,modality=12,ablation=18,factorial=24,
                               permutation=22,sensitivity=24,scope=60).items():
        assert sum(suite in j['suites'] for j in jobs.values())==expected
    d=SimpleNamespace(x=torch.zeros(10,48),text=torch.arange(50).reshape(10,5,1),text_mask=torch.arange(50).reshape(10,5)%3==0)
    x,m=d.text,d.text_mask
    transform(d,jobs['pan_cancer-CPDB-s42-perm1001'])
    perm=np.random.RandomState(1001).permutation(10)
    for src,dst in [(x,d.text),(m,d.text_mask)]:
        assert torch.equal(src[perm,:3],dst[:,:3]) and torch.equal(src[:,3:],dst[:,3:])
    assert transform(d,jobs['cancer_specific-BLCA-s42'])[1] is None
    labels=[prefix+': '+n for prefix in ('MF','METH','GE') for n in reversed(CHANNELS['16'])]
    assert indices(labels,2)==[14,15,30,31,46,47]
    rows=contrasts(dict.fromkeys(jobs,0.7),DESIGN)
    assert len(rows)==120
    assert all(abs(r['AUPRC_units'])<1e-10 for r in rows if r['suite']=='factorial')


if __name__=='__main__':
    test_design()
    print('Validated all 163 MOTAG job definitions and contrasts')



