"""Run from the project root with python -m motag.runner."""
import argparse
from pathlib import Path
import torch

from . import profiles, build_model
from . import cancer, data, emogi
from .evaluation import evaluate_run, save_json, write_rows, KEYS, summarize_seeds
from .training import train_cv, restore, predict, export_predictions, identity


def dataset(args):
    if args.profile == 'cancer_specific':
        if args.device.startswith('cuda'):
            for key in ('_jit_override_can_fuse_on_gpu','_jit_override_can_fuse_on_cpu',
                        '_jit_set_profiling_executor','_jit_set_profiling_mode'):
                if hasattr(torch._C, key):
                    getattr(torch._C, key)(False)
        return cancer.load_cancer(args.data, args.dataset, args.device, args.mapping)
    if args.profile.startswith('cpdb_'):
        if args.dataset != 'CPDB' or args.text_dir is None:
            raise ValueError('Table 3 requires CPDB and --text-dir')
        graph = emogi.load_data(args.data, 'CPDB', device=args.device, text_dir=args.text_dir)
    else:
        graph = data.load_data(args.data, args.dataset, device=args.device)
        if graph.omics_dim != 16:
            raise ValueError('Expected 16 features per view')
    return graph, data.make_splits(graph)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for cmd in ('train','predict'):
        p = sub.add_parser(cmd)
        p.add_argument('--profile', choices=list(profiles()), required=True)
        p.add_argument('--dataset', required=True)
        p.add_argument('--data', type=Path, required=True)
        p.add_argument('--text-dir', type=Path)
        p.add_argument('--mapping', type=Path)
        p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
        p.add_argument('--output', type=Path, required=True)
        if cmd == 'train':
            p.add_argument('--seed', type=int, default=42)
        else:
            p.add_argument('--checkpoint', type=Path, required=True)
    p = sub.add_parser('evaluate')
    p.add_argument('--table3', action='store_true', help='Check paired tests and aggregate three seeds')
    p.add_argument('--runs', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory')
    if args.action == 'evaluate':
        rows, details = [], []
        for i, path in enumerate(args.runs, 1):
            report = evaluate_run(path)
            details.append(report)
            row = dict(run=i, directory=str(path))
            for key in KEYS:
                row[key] = report['mean'][key]
                row[key+'_sd'] = report['sd_ddof1'][key]
            rows.append(row)
        aggregate = summarize_seeds(args.runs,details) if args.table3 else None
        args.output.mkdir(parents=True)
        if aggregate:
            save_json(args.output/'seed_summary.json',aggregate)
        write_rows(args.output/'runs.csv',rows)
        save_json(args.output/'summaries.json',details)
        return
    graph, folds = dataset(args)
    if args.action == 'train':
        train_cv(graph, folds, args.profile, args.dataset, args.seed, args.output)
    else:
        model = build_model(args.profile).to(args.device)
        epoch = restore(args.checkpoint, model, identity(graph,args.profile,args.dataset))
        scores = predict(model,graph)
        args.output.mkdir(parents=True)
        export_predictions(args.output/'predictions.csv',graph,scores)
        save_json(args.output/'prediction.json',dict(epoch=epoch,profile=args.profile,
                  dataset=args.dataset,checkpoint=args.checkpoint.name,device=args.device))


if __name__ == '__main__':
    main()

