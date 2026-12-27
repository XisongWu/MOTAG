"""Generate a deduplicated plan. Training requires --execute and an explicit suite."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DESIGN = json.loads((ROOT/'experiments/design.json').read_text())
SUITES = ('reference','baseline','modality','ablation','factorial','permutation','sensitivity','scope')


def plan(d=DESIGN):
    jobs = {}
    def add(suite, profile, dataset, seed=42, shuffle=None, width=16):
        key = '%s-%s-s%d'%(profile,dataset,seed)
        if shuffle is not None:
            key += '-perm%d'%shuffle
        if width != 16:
            key += '-k%d'%width
        row = jobs.setdefault(key, dict(id=key, profile=profile, dataset=dataset, seed=seed,
                              shuffle=shuffle, width=1 if profile=='cancer_specific' else width, suites=[]))
        row['suites'].append(suite)
    for n in d['networks']:
        add('reference','pan_cancer',n)
        for k in d['widths']:
            add('sensitivity','pan_cancer',n,width=k)
    for c in d['cancers']:
        add('reference','cancer_specific',c)
    for seed in d['seeds']:
        for mode in d['modalities']:
            add('modality',mode,'CPDB',seed)
        for n in d['paired']:
            for mode in d['factorial'].values():
                add('factorial',mode,n,seed)
    for n in d['paired']:
        for mode in ['pan_cancer']+d['ablation']:
            add('ablation',mode,n)
        add('permutation','pan_cancer',n)
        for s in d['shuffle']:
            add('permutation','pan_cancer',n,shuffle=s)
    for n in d['paired']:
        for cancer in d['cancers']:
            for width in (1,16):
                add('scope','pan_cancer',n+'_'+cancer, width=width)
    return jobs


def run(job, args, output):
    from motag.runner import dataset
    from motag.training import train_cv, identity, restore, predict, export_predictions
    from experiments.variants import transform
    from types import SimpleNamespace
    p = job['profile']
    base = Path(args.data_root)
    control = p.startswith('cpdb_')
    source = 'EMOGI' if control else 'cancer' if p=='cancer_specific' else 'augmented_h5'
    if 'scope' in job['suites']:
        from motag.data import load_data, make_splits
        net, cancer = job['dataset'].split('_')
        graph = load_data(base/'scope'/('target3' if job['width']==1 else 'pan48')/net,
                          cancer, device=args.device)
        if graph.omics_dim != job['width']:
            raise ValueError('Unexpected scope input width')
        folds = make_splits(graph)
    else:
        graph, folds = dataset(SimpleNamespace(profile=p,dataset=job['dataset'],data=base/source,
                           device=args.device,mapping=None,text_dir=base/'controls/data/text'))
    factory, experiment = transform(graph, job)
    if args.checkpoint:
        model = factory(p).to(args.device)
        meta = identity(graph,p,job['dataset'])
        if experiment:
            meta['experiment'] = experiment
            meta['model']['kwargs']['omics_dim'] = graph.omics_dim
        restore(args.checkpoint, model, meta)
        scores = predict(model,graph)
        output.mkdir(parents=True)
        export_predictions(output/'predictions.csv',graph,scores)
    else:
        train_cv(graph,folds,p,job['dataset'],job['seed'],output,factory,experiment)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--suite', choices=SUITES)
    ap.add_argument('--job')
    ap.add_argument('--data-root',type=Path)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--device',default='cuda:0')
    action = ap.add_mutually_exclusive_group()
    action.add_argument('--execute',action='store_true')
    action.add_argument('--summarize',type=Path,help='Read complete job directories from this root')
    ap.add_argument('--checkpoint',type=Path)
    args = ap.parse_args()
    if args.suite == 'baseline':
        if args.execute or args.job or args.summarize or args.checkpoint:
            ap.error('External runners are reference-only. Check their provenance before use.')
        print((ROOT/'experiments/baselines.json').read_text(encoding='utf8'))
        return
    jobs = [j for j in plan().values() if (not args.suite or args.suite in j['suites'])
            and (not args.job or j['id']==args.job)]
    if not jobs:
        ap.error('No matching jobs')
    if args.summarize:
        from motag.evaluation import evaluate_run, write_rows
        from experiments.contrasts import contrasts
        if not args.output or args.job or args.output.exists():
            ap.error('Summaries require a full suite and a new --output directory')
        values = {}
        for job in jobs:
            values[job['id']] = evaluate_run(args.summarize/job['id'])['mean']['AUPRC']
        rows = contrasts(values,DESIGN)
        args.output.mkdir(parents=True)
        write_rows(args.output/'means.csv',[dict(job=k,AUPRC=v) for k,v in values.items()])
        rows = [r for r in rows if not args.suite or r['suite']==args.suite]
        if rows:
            write_rows(args.output/'contrasts.csv',rows)
        return
    if not args.execute:
        print(json.dumps(jobs,indent=2))
        return
    if not (args.suite or args.job) or not args.data_root or not args.output:
        ap.error('Specify --suite or --job, --data-root and --output')
    if args.checkpoint and not args.job:
        ap.error('Prediction requires one --job')
    for job in jobs:
        dest = args.output/job['id']
        if dest.exists():
            ap.error('Existing output: '+str(dest))
    for job in jobs:
        if args.job:
            run(job,args,args.output/job['id'])
        else:
            subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--execute',
                            '--job',job['id'],'--output',str(args.output),
                            '--data-root',str(args.data_root),'--device',args.device],check=True)


if __name__ == '__main__':
    main()



