"""Check published fingerprints against independently obtained fixed indices."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def signatures(folder):
    with (ROOT/'manifests/datasets.csv').open(encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    if len(set(r['dataset'] for r in records)) != 22:
        raise ValueError('Expected 22 datasets')
    for r in records:
        key = r['dataset']
        tested = set()
        universe = None
        for i in range(1, 6):
            filename = '%s/fold_%02d.npz' % (key, i)
            with np.load(folder/filename, allow_pickle=False) as data:
                parts = [data[k] for k in ('train','val','test')]
            current = set()
            for part in parts:
                if (part.ndim != 1 or part.dtype.kind not in 'iu' or not len(part)
                        or part.min() < 0 or part.max() >= int(r['nodes'])
                        or len(set(part)) != len(part) or current.intersection(part)):
                    raise ValueError(filename)
                current.update(part)
            if universe is None:
                universe = current
            if current != universe or len(current) != int(r['labeled']) or tested.intersection(parts[2]):
                raise ValueError('Inconsistent partitions: '+filename)
            tested.update(parts[2])
            yield [filename] + [hashlib.sha256(a.astype('<i8').tobytes()).hexdigest() for a in parts]
        if tested != universe:
            raise ValueError('Test coverage: '+key)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    with (ROOT/'manifests/splits.csv').open(encoding='utf-8-sig') as f:
        expected = list(csv.reader(f))[1:]
    observed = list(signatures(args.folder))
    if observed != expected:
        raise SystemExit('Split fingerprint mismatch')
    print('PASS:',len(observed),'ordered fold partitions, full labeled coverage, no overlap')
