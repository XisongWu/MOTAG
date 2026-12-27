"""Validation-only selection and fold-level evaluation for MOTAG."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (auc, average_precision_score, f1_score,
                             precision_recall_curve, roc_auc_score)

KEYS = ('AUPRC', 'AP', 'AUROC', 'F1', 'Accuracy')
LEGACY = dict(AUPRC='auprc_trapezoid', AP='average_precision', AUROC='auroc', F1='f1')


def selection(profile):
    return 'AUPRC' if profile == 'cancer_specific' else 'AP'


def metrics(labels, scores):
    y, p = np.asarray(labels), np.asarray(scores)
    if y.ndim != 1 or y.shape != p.shape or set(y.tolist()) != {0, 1}:
        raise ValueError('Expected aligned scores and both binary classes')
    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError('Invalid probabilities')
    precision, recall, _ = precision_recall_curve(y, p)
    pred = p >= 0.5
    return dict(AUPRC=float(auc(recall, precision)), AP=float(average_precision_score(y, p)),
                AUROC=float(roc_auc_score(y, p)), F1=float(f1_score(y, pred, zero_division=0)),
                Accuracy=float(np.mean(y == pred)))


class EarlyStop:
    def __init__(self, patience=50):
        if patience < 1:
            raise ValueError('Patience must be positive')
        self.patience = patience
        self.best = -np.inf
        self.epoch = self.stale = 0

    def update(self, epoch, value):
        if not np.isfinite(value):
            raise ValueError('Nonfinite validation metric')
        if value > self.best:
            self.best, self.epoch, self.stale = float(value), epoch, 0
            return True
        self.stale += 1
        return False

    @property
    def stopped(self):
        return self.stale >= self.patience


def summarize(rows):
    if sorted(r['fold'] for r in rows) != [1, 2, 3, 4, 5]:
        raise ValueError('Exactly five distinct folds required')
    out = {'folds': sorted(rows, key=lambda r: r['fold']), 'mean': {}, 'sd_ddof1': {}}
    for key in KEYS:
        a = np.array([r[key] for r in rows], dtype=float)
        if not np.isfinite(a).all():
            raise ValueError(key)
        out['mean'][key] = float(a.mean())
        out['sd_ddof1'][key] = float(a.std(ddof=1))
    return out


def read_predictions(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    ids = [int(r['node_index']) for r in rows]
    if not ids or min(ids) < 0 or len(set(ids)) != len(ids):
        raise ValueError('Empty or duplicated test nodes')
    y = [float(r['label']) for r in rows]
    # The legacy cancer runner wrote float32 scores using short decimal strings.
    p = np.asarray([r.get('probability', r.get('score')) for r in rows],
                   dtype=np.float32 if 'score' in rows[0] else np.float64)
    return ids, metrics(y, p)


def evaluate_run(folder):
    folder = Path(folder)
    if (folder/'artifacts').is_dir():
        folder = folder/'artifacts'
    seen, results = set(), []
    for f in sorted(folder.glob('fold_*/test_predictions.csv')):
        ids, scores = read_predictions(f)
        if seen.intersection(ids):
            raise ValueError('Repeated test node across folds')
        seen.update(ids)
        with np.load(f.parent/'splits.npz') as s:
            if sorted(ids) != sorted(s['test']):
                raise ValueError('Prediction and split differ')
        results.append(dict(fold=int(f.parent.name.split('_')[-1]), **scores))
    return summarize(results)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf8')


def write_rows(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_seeds(paths, reports):
    """Aggregate five-fold means only within one matched Table 3 condition."""
    if len(paths) != len(reports) or len(paths) != 3:
        raise ValueError('Table 3 requires three complete runs')
    conditions = {'full':'cpdb_edge_off', 'concat':'cpdb_concat',
                  'omics_only':'cpdb_omics_only', 'text_only':'cpdb_text_only'}
    seeds, names, reference = set(), set(), None
    for path in paths:
        root = Path(path)
        if (root/'artifacts').is_dir():
            root = root/'artifacts'
        cfg = json.loads((root/'config.json').read_text(encoding='utf-8-sig'))
        name = cfg.get('profile') or conditions.get(cfg.get('modality_condition'))
        if cfg.get('dataset') != 'CPDB' or name not in conditions.values():
            raise ValueError('Expected Table 3 CPDB runs')
        names.add(name)
        seeds.add(cfg.get('base_seed', cfg.get('seed')))
        tests = {}
        for f in root.glob('fold_*/test_predictions.csv'):
            with f.open(encoding='utf-8-sig',newline='') as fp:
                tests[int(f.parent.name.split('_')[-1])] = sorted(
                    (int(r['node_index']),r['gene'],int(float(r['label']))) for r in csv.DictReader(fp))
        if reference is not None and tests != reference:
            raise ValueError('Test genes or labels differ across seeds')
        reference = tests
    if len(names) != 1 or seeds != {42,2026,3407}:
        raise ValueError('Use one condition with seeds 42, 2026 and 3407')
    result = dict(profile=names.pop(), seeds=sorted(seeds))
    for metric in KEYS:
        values = [r['mean'][metric] for r in reports]
        result[metric] = float(np.mean(values))
        result[metric+'_sd'] = float(np.std(values,ddof=1))
    return result
