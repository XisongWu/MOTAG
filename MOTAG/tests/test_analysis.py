from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from interpretation.phrase_core import permutation_shap
from biological_validation.analysis import bh, enrichment, expression_hc3
import numpy as np


def test_analysis():
    result = permutation_shap(lambda x: x[0]+2*x[1]+4*x[0]*x[1],2)
    assert np.allclose(result['phi'],[3,4])
    assert np.allclose(bh([.01,.04,.03]),[.03,.04,.04])
    assert np.allclose(enrichment([(2,.5)],2),[1,.25,.5])
    x = np.linspace(-1,1,80)
    y = 3*x+x*x
    beta,se,p = expression_hc3(x,y,np.ones((80,1)))
    assert np.allclose(beta,3*x.std(ddof=1)) and se[0]>0 and p[0]<.05


if __name__=='__main__':
    test_analysis()
    print('Analysis checks passed')
