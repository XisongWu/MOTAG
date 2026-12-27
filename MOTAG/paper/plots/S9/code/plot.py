from pathlib import Path
import pandas as pd,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,TwoSlopeNorm
from matplotlib.patches import Patch
mpl.rcParams.update({'font.family':'Arial','font.size':7.5,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'xtick.major.width':.5,'ytick.major.width':.5,'text.color':'#243349','axes.labelcolor':'#243349'})
o=Path(__file__).resolve().parents[1];r=o/'results';f=o/'figures'
def read(n):return pd.read_csv(o/'data'/n)
d=read('candidates.csv');t=read('top15.csv').fillna('');tr=read('trace.csv.gz')
t['rank_db']=t.groupby(['group','db']).cumcount()+1
t.to_csv(r/'term_key.csv',index=False)
a=read('all.csv').fillna('');a=a[a.q<.05]
assert len(d)==87910 and d.groupby('gene').size().eq(295).all() and not d.duplicated(['gene','drug_id']).any()
d['up']=(d.q<.05)&(d.beta>0);d['down']=(d.q<.05)&(d.beta<0)
s=d[d.stable];assert s.gene.nunique()==31
b=d.sort_values(['q','p']).drop_duplicates('gene').set_index('gene')
g=d.groupby('gene')[['up','down']].sum().join(b[['stable','drug','drug_id','beta','low','high','q','n']])
tr['gene']=tr.overlap298.str.split('|');tr=tr.explode('gene').drop(columns='overlap298').rename(columns={'name':'disease_name'})
links=[]
for group in [298,31]:
 u=t[t.group==group]
 z=tr.merge(u,on='id')
 z=z[z.gene.isin(s.gene if group==31 else d.gene)]
 assert set(zip(z.id,z.gene))=={(v.id,k) for v in u.itertuples() for k in v.overlap.split('|') if k}
 links.append(z[['group','gene','db','rank_db','id','name','disease','disease_name']])
 h=g[g.stable] if group==31 else g
 h=h.copy()
 for db in ['GO','KEGG']:
  for label,j in [('top15',u),('all_sig',a[a.group==str(group)])]:
   h[db+'_'+label]=[sum(k in w.split('|') for w in j[j.db==db].overlap) for k in h.index]
 h['total']=h.GO_top15+h.KEGG_top15
 h=h.sort_values(['total','q'],ascending=[False,True])
 h.to_csv(r/('joint%d.csv'%group))
 print(group,(h.total>0).sum(),((h.total>0)&(h.up+h.down>0)).sum(),(h.GO_all_sig+h.KEGG_all_sig>0).sum())
pd.concat(links).drop_duplicates().to_csv(r/'disease_trace.csv',index=False)
print(h[['total','up','down']].head(10))
purple='#67398F';teal='#338C91';red='#CD5949';gray='#E9EEF2';lilac='#CDB9DF'
def save(fig,n):
 fig.savefig(f/(n+'.pdf'))
 fig.savefig(f/(n+'.svg'))
 fig.savefig(f/(n+'.png'),dpi=300)
 fig.savefig(f/(n+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
 from PIL import Image
 preview=Image.open(f/(n+'.png'));preview.thumbnail((900,1100));preview.save(o/'checks'/(n+'.png'))
 plt.close(fig)
def title(x,y,k,v):
 fig.text(x,y,k,fontsize=12,weight='bold');fig.text(x+.035,y,v,fontsize=9,weight='bold')
def grid(ax):
 ax.set_axisbelow(True);ax.grid(axis='x',color=gray,lw=.6)
fig=plt.figure(figsize=(7.08661417,198/25.4))
title(.02,.955,'a','CTD overlap among top terms')
ax=fig.add_axes([.145,.77,.29,.135])
for i,v in enumerate(t.groupby(['group','db'],sort=False)):
 (group,db),j=v
 n=(j.shared>0).sum();l=(j.diseases>0).sum()
 ax.barh(i,15,color=gray,height=.63);ax.barh(i,l,color=lilac,height=.63);ax.barh(i,n,color=purple,height=.63)
 ax.text(n-.4,i,str(n),ha='right',va='center',color='white')
ax.set(yticks=range(4),yticklabels=['298  GO BP','298  KEGG','31  GO BP','31  KEGG'],xticks=[0,5,10,15],xlim=(0,15),xlabel='Terms per list');ax.invert_yaxis()
title(.5,.955,'b','Selected shared pathways')
ax=fig.add_axes([.757,.77,.214,.135])
ids=['KEGG:04512','KEGG:04510','KEGG:04151']
for i,k in enumerate(ids):
 vals=t[t.id==k].set_index('group').loc[[298,31],'fold'].values
 ax.plot(vals,[i,i],color='#ADB6C5');ax.scatter(vals,[i,i],c=[teal,purple],s=32,zorder=3)
ax.set(yticks=range(3),yticklabels=['ECM–receptor','Focal adhesion','PI3K–Akt'],ylim=(2.5,-.5),xticks=[0,10,20,30],xlim=(0,32),xlabel='Fold enrichment');grid(ax)
def key(x,y,c,l):
 fig.add_artist(plt.Rectangle((x,y-.005),.014,.012,color=c,transform=fig.transFigure));fig.text(x+.021,y,l,va='center')
for x,c,l in [(.04,purple,'Shared gene'),(.2,lilac,'Link only'),(.34,gray,'No link'),(.65,teal,'Frozen (298)'),(.82,purple,'Stable (31)')]:key(x,.69,c,l)
title(.02,.63,'c','Stable candidates across ranked terms')
title(.665,.63,'d','GDSC2 associations')
for i,db in enumerate(['GO','KEGG']):
 j=u[u.db==db]
 mat=[[2 if k in v.overlap.split('|') else int(k in v.genes.split('|')) for v in j.itertuples()] for k in h.index]
 ax=fig.add_axes([.133+i*.266,.117,.25,.455]);ax.imshow(mat,aspect='auto',cmap=ListedColormap([gray,lilac,purple]),interpolation='nearest',vmin=0,vmax=2)
 ax.set(yticks=range(31),yticklabels=h.index if not i else [],xticks=[0,4,9,14],xticklabels=[1,5,10,15],title=['GO BP','KEGG'][i])
 ax.set_xticks(np.arange(15)-.5,minor=True);ax.set_yticks(np.arange(31)-.5,minor=True);ax.grid(which='minor',color='white',lw=.7);ax.tick_params(which='both',length=0,pad=3)
 for sp in ax.spines.values():sp.set_visible(False)
fig.text(.39,.073,'Term rank within each database',ha='center')
ax=fig.add_axes([.7,.117,.27,.455]);ax.barh(range(31),h.down,color=teal);ax.barh(range(31),h.up,left=h.down,color=red)
ax.set(ylim=(30.5,-.5),yticks=[],xticks=[0,50,100,150,200],xlabel='Drug IDs (q < 0.05)',title='Direction of association');grid(ax)
for x,c,l in [(.035,purple,'CTD-shared gene'),(.242,lilac,'Member only'),(.416,gray,'Not a member'),(.68,teal,'Lower IC50'),(.84,red,'Higher IC50')]:key(x,.024,c,l)
save(fig,'FigS23')
fig=plt.figure(figsize=(7.08661417,196/25.4))
title(.02,.955,'a','Expression and drug response')
ax=fig.add_axes([.089,.686,.338,.218])
for sub,col,size in [(d[~d.stable],'#A6B3C1',1.5),(s,purple,3)]:
 ax.scatter(sub.beta,-np.log10(sub.q.clip(lower=1e-300)),s=size,color=col,alpha=.55,linewidth=0,rasterized=True)
ax.axhline(-np.log10(.05),ls='--',lw=.65,color=red);ax.set(xlabel='Effect per expression SD',ylabel='−log10 (BH q)')
key(.09,.609,'#A6B3C1','Other 267');key(.25,.609,purple,'Stable 31')
title(.475,.955,'b','Leading gene–drug associations')
ax=fig.add_axes([.81,.686,.166,.218])
top=b[b.stable].iloc[:8];top.to_csv(r/'forest.csv')
for i,v in enumerate(top.itertuples()):
 ax.plot([v.low,v.high],[i,i],lw=1.1,color=teal if v.beta<0 else red)
 ax.scatter(v.beta,i,color=teal if v.beta<0 else red,s=15)
ax.axvline(0,color='#677787',ls='--',lw=.7);ax.set(yticks=range(8),yticklabels=[k+' / '+l for k,l in zip(top.index,top.drug)],ylim=(7.5,-.5),xlabel='β (95% CI)',xticks=[-1,-.5,0,.5])
title(.02,.555,'c','Response profiles of all stable candidates')
ax=fig.add_axes([.124,.105,.393,.406])
drugs=s.sort_values(['q','p']).drop_duplicates('drug_id').iloc[:12]
m=s.pivot(index='gene',columns='drug_id',values='beta').loc[h.index,drugs.drug_id]
q=s.pivot(index='gene',columns='drug_id',values='q').loc[h.index,drugs.drug_id]
s[s.drug_id.isin(m.columns)].to_csv(r/'heatmap.csv',index=False)
from matplotlib.colors import LinearSegmentedColormap
scale=np.abs(m.values).max()
im=ax.imshow(m,cmap=LinearSegmentedColormap.from_list('effect',[teal,'#F7F8FA',red]),aspect='auto',vmin=-scale,vmax=scale,interpolation='nearest')
yy,xx=np.where(q.values<.05);ax.scatter(xx,yy,s=3,c='#263749',lw=0)
ax.set(yticks=range(31),yticklabels=h.index,xticks=range(len(drugs)),xticklabels=drugs.drug)
plt.setp(ax.get_xticklabels(),rotation=48,ha='right',rotation_mode='anchor');ax.tick_params(length=0,pad=3)
for sp in ax.spines.values():sp.set_visible(False)
title(.554,.555,'d','Matched comparisons')
fig.text(.59,.503,'Mean associated drug count per gene',weight='bold')
ax=fig.add_axes([.594,.238,.364,.238])
cmp=read('comparison.csv');cmp=cmp[cmp.metric=='jointBH']
for i,v in enumerate(cmp.itertuples()):
 y=2-i
 ax.text(0,y+.29,['Frozen vs background','Stable vs background','Stable vs other candidates'][i],weight='bold')
 ax.text(0,y+.055,'n = %d pairs    P = %.3f'%(v.pairs,v.p))
 ax.plot([v.target,v.control],[y,y],lw=1.4,color='#A5ABBC')
 for val,c,dy in [(v.target,purple,-.26),(v.control,teal,-.26)]:
  ax.scatter(val,y,s=23,c=c,zorder=4)
 ax.text(0,y-.24,'%.2f vs %.2f'%(v.target,v.control))
ax.set(xlim=(0,51),ylim=(-.46,2.68),yticks=[],xticks=range(0,51,10),xlabel='Drug IDs (joint BH q < 0.05)')
ax.spines['left'].set_visible(False)
key(.59,.165,purple,'Candidate');key(.781,.165,teal,'Matched control')
cb=fig.colorbar(im,cax=fig.add_axes([.593,.092,.34,.015]),orientation='horizontal');cb.set_label('Panel c     β per expression SD')
fig.text(.59,.014,'Black dots indicate BH q < 0.05 in panel c.')
save(fig,'FigS24')




