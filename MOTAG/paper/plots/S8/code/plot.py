# 180 mm quantitative grid. Stable ranking and catalogue membership differ.
# A: gene evidence, B: five case contrasts. Supplement: absolute ranks.
from pathlib import Path
import pandas as pd,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
o=Path(__file__).resolve().parents[1]
a=pd.read_csv(o/'source/integrated31.csv').sort_values(['any_resource','median_rank']).set_index('gene')
r=pd.read_csv(o/'source/ranks.csv')
assert len(a)==31 and len(r)==186
mpl.rcParams.update({'font.family':'Arial','font.size':7.5,'pdf.fonttype':42,'svg.fonttype':'none','text.color':'#203448','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'ytick.major.size':0})
teal='#007972';blue='#4269a0';gray='#687885';ink='#203448'
def save(n):
 p=o/'figures'/n
 f.savefig(str(p)+'.svg')
 f.savefig(str(p)+'.pdf')
 f.savefig(str(p)+'.png',dpi=300)
 f.savefig(str(p)+'.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
 im=Image.open(str(p)+'.png');im.thumbnail((750,920));im.save(o/'checks'/(n+'.png'))
 plt.close(f)
f=plt.figure(figsize=(7.09,8.6))
f.text(.02,.972,'a    Evidence across 31 candidates ranked in the top 100 in all six runs',size=10,weight='bold')
ax=f.add_axes([.02,.30,.96,.62]);ax.axis('off');ax.set_xlim(0,18);ax.set_ylim(30.6,-1.8)
def t(x,y,s,c=ink,b=False,h='center'):ax.text(x,y,s,color=c,weight='bold' if b else 'normal',va='center',ha=h)
cases=['FN1','ATF2','SHC1','EPHA2','RUNX2']
xs=[3,4.45,6,7.5,9,10.55,12,13.45,14.9,16.8]
for j,(lo,hi,label) in enumerate([(2.4,8.25,'Driver catalogues'),(8.4,12.65,'Gene sets'),(12.8,17.9,'Other evidence')]):
 ax.plot([lo,hi],[-1.61]*2,color=teal,lw=1)
 t((lo+hi)/2,-2.22,label,teal,True)
t(.1,-.96,'Gene',ink,True,'left')
for x,s in zip(xs,['NCG','OncoKB','IntOGen','Bailey','Cancer','Matrix','EMT','Fib.','Dep.','Study']):t(x,-.96,s,ink,True)
for i,(g,v) in enumerate(a.iterrows()):
 if i%2==0:ax.axhspan(i-.49,i+.49,color='#eff4f7',lw=0)
 t(.1,i,g,teal if g in cases else ink,g in cases,'left')
 for x,k in zip(xs,['in_ncg72','in_oncokb','IntOGen','Bailey','KEGG_PATHWAYS_IN_CANCER','NABA_CORE_MATRISOME','HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION']):
  ax.scatter(x,i,s=22 if v[k] else 5,color=(teal if x<8 else blue) if v[k] else '#c8d3db',edgecolors='none')
 u=v.filter(like='fibroblast_').astype(float)
 t(13.45,i,'%d/%d'%((u>0).sum(),u.count()))
 t(14.9,i,'NA' if not v.testable else ('q<.05' if v.validation_q<.05 else 'ns'),teal if v.validation_q<.05 else gray,v.validation_q<.05)
 t(16.8,i,dict(A='Intervention',B='Context',C='Clinical')[v.grade])
ax.axhline(12.5,color=teal,lw=.9)
f.text(.025,.275,'Large dots indicate membership.   Fib. = positive cohorts / evaluable cohorts.   Dep. = lineage test (NA, untested).',size=7)
f.text(.02,.232,'b    Rank change for five selected candidates',weight='bold',size=10)
for j,(col,label) in enumerate([('gain','No text rank − full rank'),('edge_gain','Node text rank − full rank')]):
 ax=f.add_axes([.112+.49*j,.065,.362,.125]);ax.axvline(0,c=gray,lw=.7)
 for i,g in enumerate(cases):
  for h,(net,c) in enumerate([('CPDB',teal),('STRINGdb',blue)]):
   z=r[(r.gene==g)&(r.network==net)][col]
   ax.scatter(z,i+np.arange(3)*.09-.23+h*.28,s=13,color=c,marker='o' if not h else '^',label=net if i==0 else None)
 ax.set_xscale('symlog',linthresh=10);ax.set_xticks([-50,0,10,100,1000],['−50','0','10','100','1,000']);ax.set_xlim(-110,max(1500,r[col].max()*1.25));ax.set_yticks(range(5),cases);ax.invert_yaxis();ax.set_xlabel(label)
 if not j:ax.legend(loc='lower left',bbox_to_anchor=(0,.97),frameon=False,ncol=2,handletextpad=0)
save('Fig13')
f=plt.figure(figsize=(7.09,8))
f.text(.02,.962,'Top-100 inclusion across training seeds and model variants',size=11,weight='bold')
for i,m in enumerate('BNEF'):
 ax=f.add_axes([.135+.216*i,.09,.206,.797])
 z=r.pivot(index='gene',columns=['network','seed'],values=m).loc[a.index].values
 assert z.shape==(31,6)
 ax.imshow(z<=100,cmap=mpl.colors.ListedColormap(['#f1f4f6','#acdcd5']),vmin=0,vmax=1,aspect='auto')
 for y,x in np.ndindex(z.shape):ax.text(x,y,str(int(z[y,x])),ha='center',va='center',size=6.2)
 ax.set_yticks(range(31),a.index if not i else ['']*31);ax.set_xticks(range(6),['42','2026','3407']*2,rotation=90);ax.set_title(['No text','Node text','Edge only','Full'][i],pad=18,weight='bold')
 for j,s in enumerate(['CPDB','STRINGdb']):ax.text(.25+.5*j,1.01,s,ha='center',transform=ax.transAxes,size=7)
 ax.axvline(2.5,color='white');ax.axhline(12.5,color=gray,lw=.7)
f.text(.135,.015,'Training seed within network     •     Shading indicates rank ≤ 100. Lower ranks indicate higher priority.')
save('FigS22')

