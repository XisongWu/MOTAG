"""Inference-only checks. No optimizer or parameter updates."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import torch
import numpy as np
from torch_sparse import SparseTensor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from motag import build_model, profiles
from motag.training import identity, restore, checkpoint, predict, export_predictions
from motag.evaluation import metrics, summarize, EarlyStop, selection, evaluate_run


def test_protocol():
    torch.set_num_threads(1)
    stop = EarlyStop(2)
    assert stop.update(1,0.5) and not stop.update(2,0.5)
    assert stop.update(3,0.6) and stop.stale == 0
    assert not stop.update(4,0.5) and not stop.stopped
    assert not stop.update(5,0.6) and stop.stopped and stop.epoch == 3
    m = metrics([1,0,1,0],[0.5,0.7,0.6,0.1])
    assert m['AP'] != m['AUPRC'] and m['F1'] == 0.8
    assert selection('cancer_specific') == 'AUPRC'
    try:
        summarize([])
    except ValueError:
        pass
    else:
        raise AssertionError('Incomplete run accepted')
    ids = torch.arange(10)
    a = SparseTensor(row=ids,col=ids,value=torch.ones(10),sparse_sizes=(10,10))
    with TemporaryDirectory() as folder:
        p = Path(folder)
        for name,cfg in profiles().items():
            x = torch.randn(10,3*cfg['kwargs']['omics_dim'])
            d = SimpleNamespace(adj=a,names=list('ABCDEFGHIJ'),x=x,y=ids%2,
                                text=torch.randn(10,5,768),text_mask=torch.ones(10,5,dtype=torch.bool))
            model = build_model(name)
            before = predict(model,d)
            meta = identity(d,name,'sample')
            checkpoint(p/'best.pt',model,meta,3,0.6)
            other = build_model(name)
            assert restore(p/'best.pt',other,meta)==3
            assert np.array_equal(before,predict(other,d))
            try:
                restore(p/'best.pt',other,dict(meta,dataset='wrong'))
            except ValueError:
                pass
            else:
                raise AssertionError('Dataset mismatch accepted')
        for i in range(5):
            f = p/('fold_%02d'%(i+1))
            f.mkdir()
            test = np.arange(i*2,i*2+2)
            np.savez(f/'splits.npz',test=test)
            export_predictions(f/'test_predictions.csv',d,before,test)
        assert len(evaluate_run(p)['folds']) == 5


if __name__ == '__main__':
    test_protocol()
    print('14 checkpoint round trips, early stopping and evaluation passed')
