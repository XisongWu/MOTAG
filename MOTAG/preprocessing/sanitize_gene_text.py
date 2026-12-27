"""Create an auditable modeling-only text view; never modify raw annotations.

This reduces explicit target clues. It does not establish leakage-free evaluation.
"""
import argparse
import collections
import datetime
import gzip
import json
import re
import unicodedata
from pathlib import Path

from build_gene_text import FIELDS, ASPECT, LABELS, make_combined
from prepare_ppi_gene_text import hash_file, hash_text


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC',text or '').replace('\u200b','').split())


def strip_citations(text):
    # Keep uncertainty qualifiers, e.g. "By similarity", "may" and "probably".
    text=re.sub(r'\{[^{}]*(?:ECO:|PubMed:|PMID:)[^{}]*\}',' ',text)
    text=re.sub(r'\[(?:provided by RefSeq|provided by Alliance)[^\]]*\]',' ',text,flags=re.I)
    text=re.sub(r'\(\s*(?:(?:PubMed|PMID):\s*\d+[;, ]*)+\)',' ',text,flags=re.I)
    text=re.sub(r'\b(?:PubMed|PMID):\s*\d+',' ',text,flags=re.I)
    text=re.sub(r'\(\s*(?:PubMed|PMIDs?):\s*[\d,;\s]+\)',' ',text,flags=re.I)
    return norm(text)


def split_sentences(text):
    # A deterministic splitter, not a biomedical parser. Paragraph mode is available.
    marker='\ue000'
    for abbreviation in ('e.g.','i.e.','et al.','Fig.','Figs.','Dr.','vs.'):
        text=text.replace(abbreviation,abbreviation.replace('.',marker))
    return [part.replace(marker,'.').strip() for part in re.split(r'(?<=[.!?])\s+',text) if part.strip()]


class Sanitizer:
    def __init__(self,config,profile,unit='sentence'):
        self.unit=unit
        active=set(config['profiles'][profile])
        known={r['id'] for r in config['rules']}
        if not active<=known: raise ValueError('Unknown configured rule')
        self.rules=[(r['id'],re.compile(r['pattern'],re.I)) for r in config['rules'] if r['id'] in active]

    def hits(self,text):
        return [key for key,pattern in self.rules if pattern.search(norm(text))]

    def clean_units(self,blocks):
        kept=[]; removed=[]
        for block in blocks:
            text=strip_citations(block)
            units=split_sentences(text) if self.unit=='sentence' else [text]
            for unit in units:
                unit=re.sub(r'^(?:[.;:]\s*)+(?=[A-Za-z\[])','',unit)
                if not re.search(r'\w',unit): continue
                matches=self.hits(unit)
                if matches: removed.append({'text':unit,'rules':matches})
                elif unit: kept.append(unit)
        return list(dict.fromkeys(kept)),removed


def gene_aliases(path):
    aliases={}
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            g=json.loads(line).get('gene',{})
            if g.get('gene_id') and str(g.get('tax_id'))=='9606':
                # Exact case-sensitive matching avoids turning common words into identities.
                aliases[str(g['gene_id'])]=set([g.get('symbol',''),*g.get('synonyms',[])])
    return aliases


def identity_mask(text,record,aliases):
    names=set(aliases)|{record.get('symbol','')}
    names|=set(record.get('ensembl_gene_ids',[]))|set(record.get('uniprot_accessions',[]))
    # A tiny explicit conventional spelling, rather than case-folding all aliases.
    if 'P53' in names or record.get('symbol')=='TP53': names.add('p53')
    names={name for name in names if len(name)>=3}
    if not names: return text,0
    pattern=re.compile(r'(?<![A-Za-z0-9_])(?:'+'|'.join(re.escape(x) for x in sorted(names,key=lambda s:(-len(s),s)))+r')(?![A-Za-z0-9_])')
    return pattern.subn('[GENE]',text)


def clean_record(record,cleaner,mask_names=False,aliases=()):
    # Allowlist projection: raw text_sources and raw GO definitions never enter this view.
    result={key:record[key] for key in ('tax_id','ncbi_gene_id','symbol','gene_type','ensembl_gene_ids','uniprot_accessions') if key in record}
    result['gene_key']=record['tax_id']+':'+record['ncbi_gene_id']
    segments={key:[] for key in LABELS}
    removed=[]; masked=0
    for field in ('ncbi_summary',*FIELDS):
        provenance=record.get('text_sources',{}).get(field,[])
        blocks=[x['text'] for x in provenance] if provenance else [record.get(field,'')]
        segments[field],dropped=cleaner.clean_units(blocks)
        removed.extend(dict(x,field=field) for x in dropped)
    if 'go_details' in record:
        for d in record['go_details']:
            field=ASPECT[d['aspect']]
            # GO is an indivisible annotation unit; don't sentence-split its name.
            label=f"{d['relation']}: {d['name']}"
            if d.get('annotation_extension'): label+=' [context: '+d['annotation_extension']+']'
            if d.get('gene_product_form_id'): label+=' [gene product form: '+d['gene_product_form_id']+']'
            matches=cleaner.hits(label+' '+d.get('definition',''))
            if matches:
                removed.append(dict(field=field,text=label,rules=matches,go_id=d['go_id']))
            else:
                # GO IDs, evidence codes and literature counts are not model inputs.
                segments[field].append(norm(label))
    else:
        for field in ASPECT.values():
            segments[field],dropped=cleaner.clean_units([record.get(field,'')])
            removed.extend(dict(x,field=field) for x in dropped)
    for field in segments:
        if mask_names:
            out=[]
            for text in segments[field]:
                text,n=identity_mask(text,record,aliases); masked+=n; out.append(text)
            segments[field]=out
        segments[field]=list(dict.fromkeys(norm(s) for s in segments[field] if norm(s)))
        result[field]=' '.join(segments[field])
    result['combined_text']=make_combined(segments)
    # Scan the assembled modeling string as well, not merely the source chunks.
    residual=cleaner.hits(result['combined_text'])
    if residual: raise ValueError(f'Residual configured patterns for {result["gene_key"]}: {residual}')
    return result,removed,masked


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parent
    parser.add_argument('--input',type=Path,default=root/'ppi_alignment/human_six_ppi_v1/network_gene_texts.jsonl.gz')
    parser.add_argument('--output',type=Path,required=True,help='New/empty directory')
    parser.add_argument('--rules',type=Path,default=root/'leakage_rules.json')
    parser.add_argument('--profile',choices=['cancer_driver','strict'],default='cancer_driver')
    parser.add_argument('--unit',choices=['sentence','paragraph'],default='sentence')
    parser.add_argument('--mask-own-gene',action='store_true',help='Mask exact target symbols/aliases/IDs within text; not full anonymization')
    parser.add_argument('--ncbi',type=Path,default=root/'raw/ncbi/human_gene_reports.jsonl.gz')
    args=parser.parse_args()
    out=args.output.resolve()
    if out.exists() and any(out.iterdir()): parser.error('Output must be new/empty')
    config=json.loads(args.rules.read_text(encoding='utf-8'))
    cleaner=Sanitizer(config,args.profile,args.unit)
    aliases=gene_aliases(args.ncbi) if args.mask_own_gene else {}
    out.mkdir(parents=True,exist_ok=True); (out/'model_input').mkdir(); (out/'audit').mkdir()
    report={'status':'running','profile':args.profile,'unit':args.unit,'mask_own_gene':args.mask_own_gene,
        'assumed_target':config['intended_target'],'input':str(args.input.resolve()),'input_sha256':hash_file(args.input),
        'rules_sha256':hash_file(args.rules),'script_sha256':hash_file(__file__),
        'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'claim':'Reduces configured explicit clues; NOT proof of absence of leakage.'}
    if args.mask_own_gene: report['alias_source_sha256']=hash_file(args.ncbi)
    (out/'rules_used.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    counts=collections.Counter(); rule_counts=collections.Counter(); field_counts=collections.Counter()
    keys=set(); review_examples=[]
    try:
        with gzip.open(args.input,'rt',encoding='utf-8') as source, \
                gzip.open(out/'model_input/gene_texts.jsonl.gz','wt',encoding='utf-8') as clean, \
                gzip.open(out/'audit/removed_units.jsonl.gz','wt',encoding='utf-8') as audit, \
                (out/'audit/gene_changes.jsonl').open('w',encoding='utf-8') as changes:
            for line in source:
                original=json.loads(line)
                r,dropped,masked=clean_record(original,cleaner,args.mask_own_gene,aliases.get(original['ncbi_gene_id'],set()))
                if r['gene_key'] in keys: raise ValueError('Duplicate gene key')
                keys.add(r['gene_key'])
                clean.write(json.dumps(r,ensure_ascii=False)+'\n')
                counts['genes']+=1
                counts['original_nonempty']+=bool(original['combined_text'].strip())
                counts['clean_nonempty']+=bool(r['combined_text'].strip())
                counts['became_empty']+=bool(original['combined_text'].strip()) and not bool(r['combined_text'].strip())
                counts['genes_with_dropped_units']+=bool(dropped)
                counts['removed_units']+=len(dropped); counts['masked_identity_mentions']+=masked
                counts['original_characters']+=len(original['combined_text'])
                counts['clean_characters']+=len(r['combined_text'])
                for d in dropped:
                    audit.write(json.dumps(dict(d,gene_key=r['gene_key']),ensure_ascii=False)+'\n')
                    rule_counts.update(d['rules']); field_counts[d['field']]+=1
                delta={'gene_key':r['gene_key'],'original_text_sha256':hash_text(original['combined_text']),
                    'clean_text_sha256':hash_text(r['combined_text']),
                    'original_chars':len(original['combined_text']),'clean_chars':len(r['combined_text']),
                    'removed_units':len(dropped),'masked_mentions':masked}
                changes.write(json.dumps(delta)+'\n')
                if original.get('symbol') in ('TP53','BRCA1','EGFR','PTEN','BRCA2'):
                    review_examples.append(dict(delta,symbol=original['symbol'],removed_preview=dropped[:3],clean_preview=r['combined_text'][:1200]))
        report.update(status='complete',counts=dict(counts),rule_hit_counts=dict(rule_counts),removed_units_by_field=dict(field_counts),
            residual_configured_patterns=0)
        (out/'audit/examples.json').write_text(json.dumps(review_examples,ensure_ascii=False,indent=2),encoding='utf-8')
        report['outputs']={str(p.relative_to(out)):{'bytes':p.stat().st_size,'sha256':hash_file(p)} for p in sorted(out.rglob('*')) if p.is_file()}
    except Exception as e:
        report.update(status='failed',error=repr(e)); raise
    finally:
        (out/'sanitization_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report['counts'],indent=2))


if __name__=='__main__': main()
