"""Compare regenerated pan-cancer folds to the historical ordered indices."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from motag.data import load_data, make_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('augmented_h5', type=Path)
    for option in ('cancer','mapping','emogi','text'):
        parser.add_argument('--'+option, type=Path)
    args = parser.parse_args()
    if bool(args.emogi) != bool(args.text):
        parser.error('Supply --emogi and --text together')
    torch.set_num_threads(2)
    with (ROOT/'manifests/splits.csv').open(encoding='utf-8-sig') as f:
        expected = {row[0]: row[1:] for row in list(csv.reader(f))[1:]}
    with (ROOT/'manifests/original_networks.csv').open(encoding='utf-8-sig') as f:
        networks = list(csv.DictReader(f))
    def validate(name, folds):
        if len(folds) != 5:
            raise ValueError(name)
        for i, parts in enumerate(folds, 1):
            key = '%s/fold_%02d.npz' % (name, i)
            if [hashlib.sha256(a.astype('<i8').tobytes()).hexdigest() for a in parts] != expected[key]:
                raise ValueError(key)
        print(name, '5 folds matched', flush=True)


    for row in networks:
        name = row['network']
        validate(name, make_splits(load_data(args.augmented_h5, name)))
    if args.emogi:
        from motag import emogi
        validate('CPDB_controls', make_splits(emogi.load_data(args.emogi,'CPDB',text_dir=args.text)))
    if args.cancer:
        import json
        from motag.cancer import load_cancer
        for cancer in json.loads((ROOT/'experiments/design.json').read_text('utf-8-sig'))['cancers']:
            validate('CPDB_'+cancer, load_cancer(args.cancer,cancer,mapping=args.mapping)[1])


if __name__ == '__main__':
    main()

