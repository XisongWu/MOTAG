"""Portable CPU smoke test for the paper data loader."""
import sys
import tempfile
from pathlib import Path
import h5py
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motag.data import load_data, make_splits, CATEGORIES


def test_contract():
    n = 60
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'test_with_text.h5'
        with h5py.File(path, 'w') as f:
            f.attrs['text_status'] = 'complete'
            f['gene_names'] = np.arange(n).astype('S')
            f['text_category_names'] = np.array(CATEGORIES, dtype='S')
            f['features'] = np.tile(np.arange(64), (n,1))
            f['network'] = np.eye(n)
            f['text_embeddings'] = np.ones((n,5,768), dtype='float32')
            mask = np.ones((n,5), dtype=bool)
            mask[0] = False
            f['text_mask'] = mask
            for i, key in enumerate(('train','val','test')):
                f['mask_'+key] = np.arange(n)//20 == i
                f['y_'+key] = np.arange(n)%2
        data = load_data(tmp,'test')
        assert data.x[0].tolist() == list(range(48))
        assert not data.text[0].any()
        splits = make_splits(data)
        assert len(splits) == 5
        assert sorted(np.concatenate([s[2] for s in splits])) == list(range(n))
        for x,y in zip(splits,make_splits(data)):
            assert all(np.array_equal(a,b) for a,b in zip(x,y))
        with h5py.File(path,'r+') as f:
            f['mask_train'][21] = True
        try:
            load_data(tmp,'test')
        except ValueError as exc:
            assert 'overlap' in str(exc)
        else:
            raise AssertionError('Overlapping masks accepted')


if __name__ == '__main__':
    test_contract()
    print('Data contract passed')
