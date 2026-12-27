"""Offline, auditable NCBI + UniProt + GO gene text builder (Python 3.9+)."""
import argparse
import collections
import csv
import datetime
import gzip
import hashlib
import json
import re
import sqlite3
import unicodedata
from pathlib import Path

FIELDS = {
    'uniprot_function': 'Function [CC]',
    'uniprot_catalytic_activity': 'Catalytic activity',
    'uniprot_pathway': 'Pathway',
    'uniprot_subunit': 'Subunit structure',
    'uniprot_subcellular_location': 'Subcellular location [CC]',
    'uniprot_ptm': 'Post-translational modification',
}
ASPECT = {'P': 'go_bp', 'F': 'go_mf', 'C': 'go_cc'}
NAMESPACE = {'biological_process': 'P', 'molecular_function': 'F', 'cellular_component': 'C'}
LABELS = {'ncbi_summary': 'NCBI Summary', **{k: 'UniProt '+v for k,v in FIELDS.items()},
          'go_bp': 'GO Biological Process', 'go_mf': 'GO Molecular Function', 'go_cc': 'GO Cellular Component'}


def norm(value):
    # Preserve case, punctuation, negation and biological qualifiers.
    return ' '.join(unicodedata.normalize('NFC', value or '').split())


def unique(values):
    return sorted({norm(v) for v in values if norm(v)})


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def parse_obo(path):
    terms, aliases, metadata = {}, {}, {}
    current = None

    def save():
        if current and 'id' in current:
            terms[current['id']] = current.copy()
            for alias in current.get('alt_id', []):
                aliases[alias] = current['id']

    with path.open(encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('['):
                save()
                current = {} if line == '[Term]' else None
                continue
            if ': ' not in line:
                continue
            key, value = line.split(': ', 1)
            if current is None:
                if key in ('format-version', 'data-version'):
                    metadata[key] = value
                continue
            if key in ('id', 'name', 'namespace', 'is_obsolete'):
                current[key] = value
            elif key in ('alt_id', 'replaced_by', 'consider'):
                current.setdefault(key, []).append(value)
            elif key == 'def':
                match = re.match(r'"((?:\\.|[^"\\])*)"', value)
                current['definition'] = re.sub(r'\\(.)', r'\1', match[1]) if match else value
    save()
    return terms, aliases, metadata


def choose_mapping(sources, valid_ids):
    """All authoritative candidates must agree; never infer from a symbol."""
    candidates = set().union(*sources.values()) if sources else set()
    if not candidates:
        return [], 'unmapped'
    if len(candidates) != 1:
        return [], 'ambiguous'
    gid = next(iter(candidates))
    return ([gid], 'resolved') if gid in valid_ids else ([], 'target_not_in_ncbi')


def go_reason(columns, terms, aliases, exclude_iea):
    go_id = aliases.get(columns[4], columns[4])
    term = terms.get(go_id)
    if columns[12].split('|')[0] != 'taxon:9606':
        return go_id, 'other_taxon'
    if columns[0] != 'UniProtKB':
        return go_id, 'unsupported_database'
    if 'NOT' in columns[3].split('|'):
        return go_id, 'NOT'
    if columns[6] == 'ND':
        return go_id, 'ND'
    if exclude_iea and columns[6] == 'IEA':
        return go_id, 'IEA_filtered'
    if not term:
        return go_id, 'unknown_go_id'
    if term.get('is_obsolete') == 'true':
        return go_id, 'obsolete_go_id'
    if NAMESPACE.get(term.get('namespace')) != columns[8]:
        return go_id, 'aspect_mismatch'
    return go_id, ''


def connect(path):
    db = sqlite3.connect(path)
    db.executescript('''
        PRAGMA foreign_keys=ON;
        CREATE TABLE genes(tax_id TEXT, gene_id TEXT, record TEXT NOT NULL,
            PRIMARY KEY(tax_id,gene_id));
        CREATE TABLE proteins(accession TEXT PRIMARY KEY, reviewed TEXT, source_line INTEGER, raw_json TEXT);
        CREATE TABLE mapping(accession TEXT, tax_id TEXT, gene_id TEXT, sources TEXT,
            PRIMARY KEY(accession,tax_id,gene_id), FOREIGN KEY(tax_id,gene_id) REFERENCES genes);
        CREATE INDEX mapping_gene ON mapping(tax_id,gene_id);
        CREATE TABLE mapping_audit(accession TEXT PRIMARY KEY, status TEXT, candidates TEXT);
        CREATE TABLE go_terms(go_id TEXT PRIMARY KEY, record TEXT);
        CREATE TABLE go_annotations(source_line INTEGER PRIMARY KEY, accession TEXT, go_id TEXT,
            aspect TEXT, exclusion_reason TEXT, columns_json TEXT);
        CREATE INDEX go_accession ON go_annotations(accession);
    ''')
    return db


def load_ncbi(db, path, stats):
    valid_ids, ens_index, acc_index = set(), collections.defaultdict(set), collections.defaultdict(set)
    counts = collections.Counter()
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            counts['raw_records'] += 1
            g = json.loads(line).get('gene', {})
            if not g.get('gene_id'):
                counts['empty_records'] += 1
                continue
            if str(g.get('tax_id')) != '9606':
                raise ValueError(f'NCBI tax_id missing/wrong at line {number}')
            gid = str(g['gene_id'])
            valid_ids.add(gid)
            ens = sorted(set(g.get('ensembl_gene_ids', [])))
            acc = sorted(set(g.get('swiss_prot_accessions', [])))
            for value in ens:
                ens_index[value.split('.')[0]].add(gid)
            for value in acc:
                acc_index[value].add(gid)
            record = dict(tax_id='9606', ncbi_gene_id=gid, symbol=g.get('symbol', ''),
                          gene_type=g.get('type', 'UNKNOWN'), ensembl_gene_ids=ens,
                          ncbi_uniprot_accessions=acc, ncbi_source_lines=[number],
                          ncbi_summary_segments=unique(x.get('description', '') for x in g.get('summary', [])))
            record['ncbi_summary_line_map'] = {text:[number] for text in record['ncbi_summary_segments']}
            old = db.execute('SELECT record FROM genes WHERE tax_id=? AND gene_id=?', ('9606',gid)).fetchone()
            if old:
                # Merge identical identities only; conflicting identity metadata must be resolved explicitly.
                prior = json.loads(old[0])
                for key in ('symbol', 'gene_type'):
                    if prior[key] != record[key]:
                        raise ValueError(f'Conflicting NCBI {key} for {gid}')
                for key in ('ensembl_gene_ids','ncbi_uniprot_accessions','ncbi_source_lines','ncbi_summary_segments'):
                    record[key] = sorted(set(prior[key] + record[key]))
                for text, numbers in prior['ncbi_summary_line_map'].items():
                    record['ncbi_summary_line_map'][text] = sorted(set(numbers+record['ncbi_summary_line_map'].get(text,[])))
                counts['duplicate_gene_records'] += 1
            db.execute('INSERT OR REPLACE INTO genes VALUES(?,?,?)', ('9606',gid,dump(record)))
            if number % 10000 == 0:
                db.commit()
    db.commit()
    counts['unique_gene_ids'] = len(valid_ids)
    stats['ncbi'] = dict(counts)
    print(f'NCBI: {len(valid_ids):,} unique Gene IDs', flush=True)
    return valid_ids, ens_index, acc_index


def load_uniprot(db, path, valid_ids, ens_index, acc_index, stats):
    mappings = {}
    counts = collections.Counter()
    seen = set()
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f, delimiter='\t')
        required = {'Entry','Reviewed','Organism (ID)','GeneID','Ensembl',*FIELDS.values()}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Missing UniProt columns')
        for number, row in enumerate(reader, 2):
            if row['Organism (ID)'] != '9606':
                raise ValueError(f'UniProt wrong taxon at row {number}')
            accession = row['Entry']
            if accession in seen:
                raise ValueError(f'Duplicate UniProt entry: {accession}')
            seen.add(accession)
            if row['Reviewed'] not in ('reviewed', 'unreviewed'):
                raise ValueError(f'Unknown review status: {row["Reviewed"]}')
            direct = set()
            for value in row['GeneID'].split(';'):
                value = value.strip()
                if value:
                    if not value.isdigit():
                        raise ValueError(f'Unexpected GeneID syntax: {value}')
                    direct.add(value)
            sources = {}
            if direct:
                sources['uniprot_geneid'] = direct
            if acc_index.get(accession):
                sources['ncbi_swiss_prot_accessions'] = acc_index[accession]
            # ENST is a transcript identifier. It is intentionally never joined to ENSG.
            ensg = set(re.findall(r'ENSG\d+', row['Ensembl']))
            ensembl_targets = set().union(*(ens_index.get(e, set()) for e in ensg)) if ensg else set()
            if ensembl_targets:
                sources['ensembl_gene_id'] = ensembl_targets
            counts['with_enst_not_ensg'] += bool(re.search(r'ENST\d+',row['Ensembl'])) and not bool(ensg)
            targets, status = choose_mapping(sources, valid_ids)
            source_json = dump({k:sorted(v) for k,v in sources.items()})
            db.execute('INSERT INTO proteins VALUES(?,?,?,?)', (accession,row['Reviewed'],number,dump(row)))
            db.execute('INSERT INTO mapping_audit VALUES(?,?,?)', (accession,status,source_json))
            for gid in targets:
                db.execute('INSERT INTO mapping VALUES(?,?,?,?)', (accession,'9606',gid,source_json))
            mappings[accession] = targets
            counts[status] += 1
            if number % 10000 == 0:
                db.commit()
    # NCBI accessions can still map GO even when absent from the current UniProt TSV.
    for accession in sorted(set(acc_index)-seen):
        sources = {'ncbi_swiss_prot_accessions': acc_index[accession]}
        targets, status = choose_mapping(sources, valid_ids)
        source_json = dump({k:sorted(v) for k,v in sources.items()})
        db.execute('INSERT INTO mapping_audit VALUES(?,?,?)', (accession,status,source_json))
        for gid in targets:
            db.execute('INSERT INTO mapping VALUES(?,?,?,?)', (accession,'9606',gid,source_json))
        mappings[accession] = targets
        counts['ncbi_accessions_absent_from_uniprot'] += 1
    db.commit()
    stats['uniprot_mapping'] = dict(counts)
    print(f'UniProt mapping: {dict(counts)}', flush=True)
    return mappings


def load_go(db, path, terms, aliases, metadata, mappings, exclude_iea, stats):
    counts, headers = collections.Counter(), []
    db.executemany('INSERT INTO go_terms VALUES(?,?)', [(key,dump(value)) for key,value in sorted(terms.items())])
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        batch = []
        for number, line in enumerate(f, 1):
            if line.startswith('!'):
                headers.append(line.rstrip())
                continue
            columns = line.rstrip('\r\n').split('\t')
            if len(columns) != 17:
                raise ValueError(f'Invalid GAF row {number}: {len(columns)} columns')
            go_id, reason = go_reason(columns, terms, aliases, exclude_iea)
            if not reason and not mappings.get(columns[1]):
                reason = 'unmapped_or_ambiguous_accession'
            batch.append((number,columns[1],go_id,columns[8],reason,dump(columns)))
            counts[reason or 'eligible'] += 1
            if len(batch) >= 10000:
                db.executemany('INSERT INTO go_annotations VALUES(?,?,?,?,?,?)',batch)
                db.commit()
                batch.clear()
        db.executemany('INSERT INTO go_annotations VALUES(?,?,?,?,?,?)',batch)
    version = metadata.get('data-version','').split('releases/')[-1]
    versions = [x for x in headers if x.startswith('!go-version:')]
    if not version or not versions or not all(version in x for x in versions):
        raise ValueError('GO GAF/OBO release mismatch or missing version')
    db.commit()
    stats['go'] = dict(counts)
    stats['go_metadata'] = dict(obo=metadata, gaf_headers=headers)
    print(f'GO: {dict(counts)}', flush=True)


def aggregate_go(rows, terms):
    groups = {}
    for number, accession, go_id, aspect, encoded in rows:
        c = json.loads(encoded)
        # Extensions and isoform context are part of identity, never discarded by term deduplication.
        key = (go_id, aspect, c[3], c[15], c[16], c[12])
        if key not in groups:
            groups[key] = dict(go_id=go_id, name=terms[go_id].get('name',''),
                definition=terms[go_id].get('definition',''), aspect=aspect, relation=c[3],
                annotation_extension=c[15], gene_product_form_id=c[16], taxon=c[12],
                evidence_codes=set(), references=set(), uniprot_accessions=set(),
                assigned_by=set(), source_lines=set(), with_from=set(), dates=set(), original_go_ids=set())
        g = groups[key]
        for field, values in (
            ('evidence_codes',[c[6]]), ('references',c[5].split('|')),
            ('uniprot_accessions',[accession]), ('assigned_by',[c[14]]),
            ('source_lines',[number]), ('with_from',[c[7]]), ('dates',[c[13]]), ('original_go_ids',[c[4]])):
            g[field].update(v for v in values if v != '')
    return [{k:sorted(v) if isinstance(v,set) else v for k,v in groups[key].items()} for key in sorted(groups)]


def make_combined(segments):
    seen, sections = set(), []
    for field, label in LABELS.items():
        selected = []
        for text in segments.get(field, []):
            text = norm(text)
            if text and text not in seen:
                seen.add(text)
                selected.append(text)
        if selected:
            sections.append(f'[{label}] ' + ' '.join(selected))
    return '\n'.join(sections)


def build_record(db, base, terms, reviewed_only):
    gid = base['ncbi_gene_id']
    record = {k:v for k,v in base.items() if k not in ('ncbi_summary_segments','ncbi_summary_line_map')}
    segments = {'ncbi_summary': base['ncbi_summary_segments'], **{k:[] for k in FIELDS}, **{k:[] for k in ASPECT.values()}}
    mappings = db.execute('SELECT accession,sources FROM mapping WHERE tax_id=? AND gene_id=? ORDER BY accession', ('9606',gid)).fetchall()
    record['uniprot_accessions'] = [row[0] for row in mappings]
    record['uniprot_mapping_evidence'] = {row[0]:json.loads(row[1]) for row in mappings}
    record['uniprot_review_status'] = {}
    text_sources = {'ncbi_summary': [dict(text=x, source='NCBI', source_lines=base['ncbi_summary_line_map'][x]) for x in segments['ncbi_summary']]}
    proteins = db.execute('''SELECT p.accession,p.reviewed,p.source_line,p.raw_json FROM mapping m
        JOIN proteins p ON p.accession=m.accession WHERE m.tax_id=? AND m.gene_id=? ORDER BY p.accession''',('9606',gid))
    text_groups = {k:{} for k in FIELDS}
    enst = set()
    for accession, review, number, encoded in proteins:
        row = json.loads(encoded)
        record['uniprot_review_status'][accession] = review
        enst.update(re.findall(r'ENST\d+(?:\.\d+)?', row['Ensembl']))
        if reviewed_only and review != 'reviewed':
            continue
        for field, column in FIELDS.items():
            text = norm(row[column])
            if text:
                text_groups[field].setdefault(text, []).append(dict(accession=accession,reviewed=review,source_line=number))
    record['ensembl_transcript_ids'] = sorted(enst)
    for field, groups in text_groups.items():
        segments[field] = sorted(groups)
        text_sources[field] = [dict(text=text,source='UniProt',entries=groups[text]) for text in sorted(groups)]
    go_rows = db.execute('''SELECT a.source_line,a.accession,a.go_id,a.aspect,a.columns_json
        FROM mapping m JOIN go_annotations a ON a.accession=m.accession
        WHERE m.tax_id=? AND m.gene_id=? AND a.exclusion_reason=''
        ORDER BY a.go_id,a.source_line''', ('9606',gid))
    details = aggregate_go(go_rows, terms)
    for d in details:
        text = f"{d['relation']}: {d['name']} ({d['go_id']}; evidence: {', '.join(d['evidence_codes'])})"
        if d['annotation_extension']:
            text += f" [context: {d['annotation_extension']}]"
        if d['gene_product_form_id']:
            text += f" [gene product form: {d['gene_product_form_id']}]"
        if '|' in d['taxon']:
            text += f" [taxa: {d['taxon']}]"
        segments[ASPECT[d['aspect']]].append(text)
    for key in segments:
        segments[key] = unique(segments[key])
        record[key] = ' '.join(segments[key])
    record['text_sources'] = text_sources
    record['go_details'] = details
    record['combined_text'] = make_combined(segments)
    record['missing_sources'] = [source for source, exists in (
        ('ncbi_summary',bool(record['ncbi_summary'])), ('go',bool(details)),
        ('uniprot_function',bool(record['uniprot_function']))) if not exists]
    return record


def export(db, output, terms, args, stats):
    columns = ['tax_id','ncbi_gene_id','symbol','gene_type','ensembl_gene_ids','uniprot_accessions',
               'ncbi_summary',*FIELDS,'go_bp','go_mf','go_cc','combined_text','missing_sources']
    coverage = collections.Counter()
    by_type = collections.defaultdict(collections.Counter)
    with gzip.open(output/'gene_texts.jsonl.gz','wt',encoding='utf-8',compresslevel=6) as jf, \
            gzip.open(output/'gene_texts.tsv.gz','wt',encoding='utf-8',newline='',compresslevel=6) as tf, \
            (output/'examples.jsonl').open('w',encoding='utf-8') as examples:
        writer = csv.DictWriter(tf,fieldnames=columns,delimiter='\t')
        writer.writeheader()
        for (encoded,) in db.execute('SELECT record FROM genes ORDER BY tax_id,CAST(gene_id AS INTEGER)'):
            base = json.loads(encoded)
            if args.exclude_biological_regions and base['gene_type']=='BIOLOGICAL_REGION':
                continue
            record = build_record(db,base,terms,args.reviewed_only)
            jf.write(dump(record)+'\n')
            writer.writerow({key:dump(record[key]) if isinstance(record[key],list) else record[key] for key in columns})
            if record['ncbi_gene_id'] in ('1956','7157','672','675','5728'):
                examples.write(dump(record)+'\n')
            for counter in (coverage,by_type[record['gene_type']]):
                counter['records'] += 1
                for field in ('ncbi_summary','go_bp','go_mf','go_cc','uniprot_function','combined_text'):
                    counter['with_'+field] += bool(record[field])
                counter['with_any_go'] += bool(record['go_details'])
                counter['with_uniprot_mapping'] += bool(record['uniprot_accessions'])
            if coverage['records'] % 20000 == 0:
                print(f"Export: {coverage['records']:,} records",flush=True)
    with (output/'id_mapping.tsv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,delimiter='\t')
        writer.writerow(['tax_id','ncbi_gene_id','uniprot_accession','mapping_evidence'])
        writer.writerows(db.execute('SELECT tax_id,gene_id,accession,sources FROM mapping ORDER BY CAST(gene_id AS INTEGER),accession'))
    with (output/'mapping_issues.tsv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,delimiter='\t')
        writer.writerow(['uniprot_accession','status','candidate_gene_ids_by_source'])
        writer.writerows(db.execute("SELECT * FROM mapping_audit WHERE status!='resolved' ORDER BY accession"))
    stats['coverage'] = dict(coverage)
    stats['coverage_by_gene_type'] = {k:dict(v) for k,v in sorted(by_type.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, help='New/empty output directory; default processed/run_TIMESTAMP')
    parser.add_argument('--exclude-biological-regions', action='store_true', help='Exclude BIOLOGICAL_REGION from final text export only')
    parser.add_argument('--reviewed-only', action='store_true', help='Use only reviewed UniProt mechanism text; GO evidence policy is independent')
    parser.add_argument('--exclude-iea', action='store_true', help='Exclude IEA GO annotations from text, retaining original annotation rows')
    args=parser.parse_args()
    root=args.root.resolve()
    output=(args.output or root/'processed'/datetime.datetime.now().strftime('run_%Y%m%d_%H%M%S')).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Output must be new or empty; choose another --output to preserve previous results.')
    inputs={
        'ncbi':root/'raw/ncbi/human_gene_reports.jsonl.gz',
        'uniprot':root/'raw/uniprot/human_all_uniprot.tsv',
        'gaf':root/'raw/go/HUMAN-uniprot.gaf.gz',
        'obo':root/'raw/go/go-basic.obo',
    }
    for path in inputs.values():
        if not path.is_file():
            parser.error(f'Missing input: {path}')
    output.mkdir(parents=True,exist_ok=True)
    stats={'schema_version':'1.0','status':'running','started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'options':{'exclude_biological_regions':args.exclude_biological_regions,'reviewed_only':args.reviewed_only,'exclude_iea':args.exclude_iea},
           'inputs':{k:{'path':str(p),'sha256':sha256(p),'bytes':p.stat().st_size} for k,p in inputs.items()},
           'script_sha256':sha256(Path(__file__))}
    report=output/'build_report.json'
    report.write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    db=connect(output/'provenance.sqlite')
    try:
        terms,aliases,metadata=parse_obo(inputs['obo'])
        valid,ens,acc=load_ncbi(db,inputs['ncbi'],stats)
        mappings=load_uniprot(db,inputs['uniprot'],valid,ens,acc,stats)
        load_go(db,inputs['gaf'],terms,aliases,metadata,mappings,args.exclude_iea,stats)
        export(db,output,terms,args,stats)
        assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
        db.close()
        stats['outputs']={p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in sorted(output.iterdir()) if p!=report}
        stats['status']='complete'
        stats['finished_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    except Exception as exc:
        stats['status']='failed'
        stats['error']=repr(exc)
        raise
    finally:
        report.write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
        db.close()
    print(f'Complete: {output}\n{json.dumps(stats["coverage"],indent=2)}',flush=True)


if __name__=='__main__':
    main()
