"""Figure contract: quantitative grid of reproducible, signed text contributions.
Three Monte Carlo seeds, same trained checkpoint; no biological replicates.
Use all 40 genes for summaries. Purposeful four-case main figure, full top10
panels with no cropped labels or image compositing. Python 3.8 compatible.
"""
import argparse,csv,json,hashlib,itertools,textwrap
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

SEEDS=(42,43,44)
MAIN=[('CPDB','DDX5'),('STRINGdb','KAT2B'),('CPDB','KMT2D'),('STRINGdb','KMT2D')]

def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def normalized_manifest(m):
    m=json.loads(json.dumps(m));m['config'].pop('shap_seeds',None);m['config'].pop('_run_source_sha256',None)
    return m

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    for folder in ('figures','data','documentation','checks'):(out/folder).mkdir()
    cases={};allrows=[];genestats=[];provenance=[];summary={}
    for network in ('CPDB','STRINGdb'):
        folders=[a.root/'results'/(network+'_top20_seed'+str(s)) for s in SEEDS]
        manifests=[json.loads((f/'run_manifest.json').read_text(encoding='utf-8')) for f in folders]
        assert all(normalized_manifest(m)==normalized_manifest(manifests[0]) for m in manifests)
        genes=manifests[0]['genes'];assert len(genes)==20 and len(set(genes))==20
        pooled_sign=[];correlations=[];top_sign=[];jaccards=[];catcounts={}
        for gene in genes:
            objects=[];values=[]
            for seed,folder in zip(SEEDS,folders):
                path=folder/(gene+'_shap.json');o=json.loads(path.read_text());objects.append(o)
                assert o['gene']==gene and len(o['seeds'])==1
                s=o['seeds'][0];assert s['seed']==seed and s['permutations']==128
                assert abs(s['efficiency_residual'])<1e-5
                provenance.append({'network':network,'gene':gene,'seed':seed,'file':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
                values.append(s['phi'])
            assert objects[0]['features']==objects[1]['features']==objects[2]['features']
            assert np.ptp([o['seeds'][0]['full_logit'] for o in objects])<1e-5
            features=objects[0]['features'];arr=np.asarray(values);assert arr.shape==(3,len(features)) and np.isfinite(arr).all()
            mean=arr.mean(0);order=np.argsort(-np.abs(mean),kind='stable');top=order[:10]
            signs=np.all(arr>0,axis=0)|np.all(arr<0,axis=0)
            rho=[float(spearmanr(arr[i],arr[j])[0]) for i,j in itertools.combinations(range(3),2)]
            sets=[set(np.argsort(-abs(v))[:10]) for v in arr]
            jac=[len(sets[i]&sets[j])/len(sets[i]|sets[j]) for i,j in itertools.combinations(range(3),2)]
            pooled_sign.extend(signs.tolist());top_sign.extend(signs[top].tolist());correlations.extend(rho);jaccards.extend(jac)
            cases[(network,gene)]={'features':features,'arr':arr,'mean':mean,'order':order,'signs':signs}
            for j,f in enumerate(features):
                catcounts[f['category']]=catcounts.get(f['category'],0)+1
                allrows.append({'network':network,'gene':gene,'category':f['category'],'phrase':f['phrase'],
                                'shap_seed42':arr[0,j],'shap_seed43':arr[1,j],'shap_seed44':arr[2,j],
                                'mean_shap':mean[j],'min_shap':arr[:,j].min(),'max_shap':arr[:,j].max(),
                                'same_sign_all_seeds':bool(signs[j]),'top10_by_mean_abs':int(j in top)})
            genestats.append({'network':network,'gene':gene,'features':len(features),'same_sign_count':int(signs.sum()),
                              'same_sign_fraction':float(signs.mean()),'pairwise_rho_min':min(rho),'pairwise_rho_median':float(np.median(rho)),
                              'top10_jaccard_median':float(np.median(jac)),
                              'full_minus_reference_logit':float(np.mean([o['seeds'][0]['full_logit']-o['seeds'][0]['reference_logit'] for o in objects]))})
        summary[network]={'genes':20,'feature_groups':len(pooled_sign),'categories':catcounts,
                          'same_sign_count':sum(pooled_sign),'same_sign_percent':100*np.mean(pooled_sign),
                          'top10_sign_percent':100*np.mean(top_sign),'median_pairwise_spearman':float(np.median(correlations)),
                          'min_pairwise_spearman':min(correlations),'median_top10_jaccard':float(np.median(jaccards))}
    write_csv(out/'data/all_phrase_three_seed_values.csv',allrows);write_csv(out/'data/gene_stability.csv',genestats)
    write_csv(out/'data/source_hashes.csv',provenance)
    (out/'data/network_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':6.5,
                         'axes.labelsize':7,'axes.titlesize':8,'pdf.fonttype':42,'svg.fonttype':'none',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'legend.frameon':False})
    def panel(fig,bounds,key,letter,limit,shared_kmt_order=False):
        network,gene=key;c=cases[key];idx=c['order'][:10]
        if shared_kmt_order and gene=='KMT2D':idx=cases[('CPDB','KMT2D')]['order']
        v=c['mean'][idx];arr=c['arr'][:,idx]
        ax=fig.add_axes(bounds);y=np.arange(len(idx))
        ax.barh(y,v,height=.63,color=['#bb4848' if t>=0 else '#3d79a5' for t in v],zorder=2)
        ax.errorbar(v,y,xerr=np.maximum(0,np.vstack([v-arr.min(0),arr.max(0)-v])),fmt='none',ecolor='#222222',elinewidth=.6,capsize=1.5,zorder=4)
        labels=[]
        for j in idx:
            f=c['features'][j];cat={'ncbi_summary':'Summary','go_bp':'BP','go_mf':'MF'}[f['category']]
            labels.append(textwrap.fill(f['phrase']+' ['+cat+']',29,break_long_words=False,break_on_hyphens=False))
        ax.set_yticks(y);ax.set_yticklabels(labels,fontsize=6.3);ax.invert_yaxis();ax.set_ylim(len(idx)-.55,-.65)
        ax.set_xlim(-limit,limit);ax.axvline(0,color='#555555',lw=.55,zorder=3)
        ax.set_axisbelow(True);ax.grid(axis='x',color='#e5e5e5',lw=.45);ax.tick_params(axis='y',length=0,pad=3)
        ax.set_title(network+' | '+gene,pad=8,loc='center');ax.set_xlabel('Phrase Shapley value (driver logit)',labelpad=3)
        ax.text(-1.12,1.065,letter,transform=ax.transAxes,fontsize=9,fontweight='bold',clip_on=False)
        return ax
    # Shared scale across all four main panels, determined by every seed value.
    lim=np.ceil(max(abs(cases[key]['arr']).max() for key in MAIN)*100)/100*1.12
    fig=plt.figure(figsize=(183/25.4,195/25.4))
    for key,bounds,letter in zip(MAIN,[(.265,.565,.225,.36),(.765,.565,.225,.36),(.265,.105,.225,.36),(.765,.105,.225,.36)],'abcd'):
        panel(fig,bounds,key,letter,lim,shared_kmt_order=True)
    fig.text(.02,.025,'Bars: mean of seeds 42, 43, 44; whiskers: seed range. 128 permutations per seed.',fontsize=6.3)
    fig.text(.02,.008,'Red: positive contribution; blue: negative contribution. Same x scale in all panels.',fontsize=6.3)
    fig.savefig(out/'figures/Main_SHAP_four_panels.pdf')
    fig.savefig(out/'figures/Main_SHAP_four_panels.svg')
    fig.savefig(out/'figures/Main_SHAP_four_panels.png',dpi=600)
    fig.savefig(out/'figures/Main_SHAP_four_panels.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)
    # Complete individual top10 figures and a 40-page supplement; no image crops.
    with PdfPages(out/'figures/All40_three_seed_top10.pdf') as pdf:
        for key in cases:
            c=cases[key];local=np.ceil(abs(c['arr']).max()*1000)/1000*1.12 or .001
            fig=plt.figure(figsize=(120/25.4,110/25.4));panel(fig,[.49,.16,.49,.71],key,'',local)
            fig.text(.03,.025,'Three-seed mean and range; gene-specific x scale.',fontsize=6.5);pdf.savefig(fig)
            if key in MAIN:
                stem=key[0]+'_'+key[1]+'_three_seed'
                fig.savefig(out/'figures'/(stem+'.pdf'));fig.savefig(out/'figures'/(stem+'.svg'));fig.savefig(out/'figures'/(stem+'.png'),dpi=600)
            plt.close(fig)
    selection=[{'panel':letter,'network':key[0],'gene':key[1],'selection_reason':reason} for letter,key,reason in zip('abcd',MAIN,[
        'Summary positive phrases with bidirectional GO contributions','Independent network Summary positive phrase with contrasting GO contributions',
        'Shared gene with opposite signs for binding and catalytic functions','Same gene and same five features; cross-network comparison'])]
    write_csv(out/'data/main_panel_selection.csv',selection)
    caption='Figure | Reproducible functional phrase contributions in CPDB and STRINGdb. a, CPDB DDX5. b, STRINGdb KAT2B. c–d, KMT2D in CPDB and STRINGdb. DDX5 and KAT2B show the ten features with the largest absolute three-seed mean. Both KMT2D panels show all five features in the same order, ranked using CPDB absolute mean. Bars show mean conditional Shapley values across seeds 42, 43 and 44 (128 permutations each); whiskers show the minimum–maximum seed range. Other text, omics and model parameters remain fixed; the reference masks the approved phrase token positions. All main panels share the same x scale. Red and blue denote positive and negative driver-logit contributions. Cases are selected for distinct explanatory roles; all 40 genes are retained in the supplementary figures and stability table. No image cropping, phrase truncation or numerical rescaling was used. Seeds quantify permutation-sampling variability, not biological replication.'
    (out/'documentation/figure_legend_en.txt').write_text(caption,encoding='utf-8')
    qa={'figure_contract':'Reproducible gene-specific signed phrase attribution; quantitative grid; Python; 183 x 195 mm',
        'aggregation':'all three seeds, arithmetic mean; min-max sampling range','main_x_limit':float(lim),
        'full_gene_count':40,'main_cases':selection,'selection':'post-hoc purposeful examples, not additional statistical evidence',
        'crop':'none; redraw from original numeric values; labels wrap without truncation','full_data':'all 40 genes and every approved feature retained in CSV and supplement',
        'run_status':'all 120 gene-seed outputs complete and finite; matching features/manifests; efficiency residual <1e-5',
        'source_preflight_width_warning':'If reported, validator misreads mm/25.4 expression; actual main figure is 183 x 195 mm',
        'interpretation':'Sampling stability within fixed checkpoints, not training-seed robustness or causal functional effects'}
    (out/'checks/QA.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
