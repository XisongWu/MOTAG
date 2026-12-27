"""Rebuild the paper text pipeline from local sources. No downloads."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from prepare_ppi_gene_text import hash_file, NETWORKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'networks', 'encoder', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    lock = json.loads((here/'data_versions.json').read_text())
    root, nets, model, out = [p.resolve() for p in (args.root, args.networks, args.encoder, args.output)]
    for name, digest in lock['raw'].items():
        files = list((root/'raw').glob('*/'+name))
        if len(files) != 1 or hash_file(files[0]) != digest:
            raise ValueError('Raw source mismatch: '+name)
    for name, digest in lock['encoder']['model_files_sha256'].items():
        if hash_file(model/name) != digest:
            raise ValueError('Encoder mismatch: '+name)
    for name in NETWORKS:
        if not (nets/(name+'_multiomics.h5')).is_file():
            raise FileNotFoundError(name)
    if args.check_only:
        print('Verified annotation and encoder hashes. Six network files present.')
        return
    out.mkdir(parents=True, exist_ok=False)

    def run(script, *params):
        subprocess.run([sys.executable, str(here/(script+'.py')), *map(str, params)], check=True)

    run('build_gene_text','--root',root,'--output',out/'genes')
    for index, source in enumerate([out/'genes/gene_texts.jsonl.gz', out/'clean/model_input/gene_texts.jsonl.gz']):
        run('prepare_ppi_gene_text','--root',root,'--networks-dir',nets,'--source',source,
            '--output',out/('alignment%d'%index))
        if index == 0:
            run('sanitize_gene_text','--input',out/'alignment0/network_gene_texts.jsonl.gz',
                '--ncbi',root/'raw/ncbi/human_gene_reports.jsonl.gz','--mask-own-gene',
                '--profile','cancer_driver','--unit','sentence','--rules',here/'leakage_rules.json',
                '--output',out/'clean')
    run('prepare_five_category_text','--prepared',out/'alignment1','--output',out/'prepared')
    run('encode_category_text','--prepared',out/'prepared','--model-path',model,'--device',args.device,
        '--batch-size',4,'--documents-per-batch',16,'--max-tokens',512,'--output',out/'embeddings')
    run('export_category_h5','--prepared',out/'prepared','--bundle',out/'embeddings',
        '--output',out/'augmented_h5','--copy-original')


if __name__ == '__main__':
    main()
