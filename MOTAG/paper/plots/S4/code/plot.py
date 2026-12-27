from pathlib import Path
import numpy as np,pandas as pd, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
import logging,sys
logging.getLogger('fontTools').setLevel(logging.ERROR)
o=Path(__file__).resolve().parents[1]
def read(tag,n):return pd.read_csv(o/'source'/(tag+'_'+n+'.csv'))
x=read('B','candidates')
e=pd.concat([read(t,'enrichment') for t in 'IB'])
m=pd.concat([read(t,'model_hits') for t in 'IB'])
assert x.current.nunique()==298 and m.shape[0]==96
c=['#007D79','#466FA4','#C36536'];D='#153348';G='#687F90';L='#E6EDF1'
mpl.rcParams.update({'font.family':'Arial','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#ACBDC5','axes.linewidth':.6,'text.color':D,'xtick.color':D,'ytick.color':D,'axes.labelcolor':D,'axes.titleweight':'bold','axes.titlesize':9,'axes.titlecolor':D,'ytick.major.size':0,'xtick.major.size':2,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none'})
pdf=PdfPages(o/'reports/Driver_validation.pdf')
def page(num,title,sub):
 global f,name
 name='Fig'+num;f=plt.figure(figsize=(7.2,6.6))
 f.text(.033,.952,'FIG. '+num,color=c[0],weight='bold',size=9)
 f.text(.155,.952,title,weight='bold',size=12)
 f.text(.033,.917,sub,color=G)
def panel(pos,title,grid='x'):
 a=f.add_axes(pos);a.set_title(title,loc='left',pad=9);a.set_axisbelow(True)
 if grid:a.grid(axis=grid,color=L,lw=.65)
 return a
def save(note):
 f.text(.034,.023,note,fontsize=7.3,color=G)
 pdf.savefig(f)
 for ext in ['png','pdf','svg','tiff']:
  f.savefig(o/'figures'/(name+'.'+ext),dpi=600 if ext=='tiff' else 320,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}))
 f.savefig(o/'checks'/(name+'.png'),dpi=112);plt.close(f)
def row(k,n):return e[(e.resource==k)&(e.n==n)].iloc[0]
labs=['IntOGen','IntOGen*','Bailey et al.'];keys=['all','restricted','Bailey']
page('11','Candidate genes are enriched in two driver catalogues','Six-network union   /   298 unique candidates                                         * IntOGen excluding TCGA, PanCanAtlas and PCAWG labels')
a=panel([.138,.613,.355,.218],'a   Observed and expected hits')
for j,k in enumerate(keys):
 r=row(k,298);y=2-j
 a.plot([r.expected,r.hits],[y,y],lw=2.5,color='#BEDCD9');a.scatter(r.expected,y,s=32,color='white',edgecolors=G,zorder=3);a.scatter(r.hits,y,color=c[0],s=32,zorder=4)
 for xx,lab in [(r.expected,'%.2f'%r.expected),(r.hits,str(r.hits))]:a.text(xx,y+.2,lab,ha='center',weight='bold')
a.set_xlim(0,24);a.set_ylim(-.35,2.6);a.set_yticks(range(3),labs[::-1]);a.set_xlabel('Genes among 298 candidates')
a=panel([.643,.613,.323,.218],'b   Enrichment over background')
for j,k in enumerate(keys):
 for l,n in enumerate([298,266]):
  r=row(k,n);y=2-j+.16-.32*l
  a.barh(y,r.fold,height=.24,color=c[l]);a.text(r.fold+.12,y,'%.2f×'%r.fold,va='center',size=7.5)
a.axvline(1,color=D,ls='--',lw=.7);a.set_xlim(0,8.45);a.set_yticks(range(3),labs[::-1]);a.set_xlabel('Observed / expected')
f.text(.138,.525,'Open circle   Matched expectation',color=G);f.text(.138,.502,'Filled circle   Observed',color=c[0])
f.text(.644,.525,'Union (298)',color=c[0],weight='bold');f.text(.644,.502,'Covered by all six networks (266)',color=c[1],weight='bold')
a=panel([.037,.287,.925,.14],'c   Catalogue overlap among the 33 supported candidates',None)
a.set_xlim(0,33);a.set_ylim(0,1);a.axis('off')
parts=[x['all']&~x.Bailey,x['all']&x.Bailey,~x['all']&x.Bailey];pos=0
for mask,col,txt in zip(parts,[c[0],D,c[1]],['IntOGen only','Both','Bailey only']):
 n=int(mask.sum());a.barh(.64,n,left=pos,height=.56,color=col,edgecolor='white');a.text(pos+n/2,.64,txt+'   '+str(n),color='white',ha='center',va='center',weight='bold');pos+=n
a.text(0,.04,'30 also appeared in NCG or OncoKB. The three additional IntOGen hits were IRAK1, SDCBP and WNT1.',size=8)
for i,n in enumerate(['CPDB','STRINGdb']):
 a=panel([.138+.482*i,.106,.34,.126],['d   CPDB','e   STRINGdb'][i]);a.axvline(0,color=D,lw=1,ls='--',zorder=0)
 for j,k in enumerate(keys):
  b=m[(m.resource==k)&(m.network==n)].pivot(index='seed',columns='group',values='hits')
  for l,s in enumerate([42,2026,3407]):a.scatter(b.loc[s,'F']-b.loc[s,'B'],2-j+.23*(1-l),s=22,color=c[l],marker=['o','s','^'][l])
 a.set_xlim(-5.6,4);a.set_ylim(-.5,2.5);a.set_yticks(range(3),labs[::-1]);a.set_xlabel('Top 100 hits: full minus no text')
 for l,s in enumerate([42,2026,3407]):a.text(.49+.18*l,1.15,str(s),transform=a.transAxes,color=c[l],weight='bold',fontsize=7.3)
save('b  All six tests have BH q < 0.00001.   d–e  From top to bottom within each row: training seeds 42, 2026 and 3407.')
page('S4','Evidence profiles and model comparisons','The two driver catalogues can share cohorts. CancerMine search coverage is shown separately from driver evidence.')
a=panel([.152,.665,.809,.173],'a   Annotation profiles of the 33 candidates with catalogue support',None)
z=pd.concat([x[l].sort_values('current') for l in parts]);assert len(z)==33
a.imshow(z[['all','restricted','Bailey','in_ncg72','in_oncokb']].values.astype(int).T,aspect='auto',cmap=ListedColormap([L,c[0]]))
a.set_xticks(range(33),z.current,rotation=65,ha='right',fontsize=7);a.set_yticks(range(5),['IntOGen','Restricted','Bailey et al.','NCG 7.2','OncoKB'])
for i in np.arange(.5,33):a.axvline(i,color='white',lw=.7)
for i in np.arange(.5,5):a.axhline(i,color='white',lw=.7)
for i in [15.5,20.5]:a.axvline(i,color=D,lw=1.3)
for i,k in enumerate(keys):
 a=panel([.127+i*.297,.318,.245,.2],['b   IntOGen','c   IntOGen restricted','d   Bailey et al.'][i],None)
 v=m[m.resource==k].pivot(index=['network','seed'],columns='group',values='hits').loc[:,list('BNEF')]
 a.imshow(v,aspect='auto',vmin=0,vmax=13,cmap='GnBu');a.set_xticks(range(4),list('BNEF'));a.set_yticks(range(6),[n+'  '+str(s) if i==0 else str(s) for n,s in v.index],fontsize=7)
 for (l,j),value in np.ndenumerate(v.values):a.text(j,l,str(value),ha='center',va='center',color='white' if value>=9 else D)
 a.axhline(2.5,color='white',lw=2)
f.text(.13,.254,'Top 100 hits   /   B  No text     N  Node text only     E  Semantic edges only     F  Full model',size=8)
a=panel([.042,.054,.925,.148],'e   CancerMine search index coverage',None);a.axis('off')
for j,txt in enumerate(['Candidate set','Observed','Expected','Ratio','BH q']):
 xx=[0,.41,.59,.77,.91][j];a.text(xx,.82,txt,weight='bold',transform=a.transAxes)
 for l,n in enumerate([298,141]):
  r=row('CM_index',n);a.text(xx,.51-l*.31,[['All 298 candidates','141 outside NCG and OncoKB'][l],str(r.hits),'%.2f'%r.expected,'%.3f×'%r.fold,'%.3f'%r.q_two_8][j],transform=a.transAxes)
save('a  Teal indicates a catalogue or annotation match.   e  Index membership alone does not identify a driver role.')
pdf.close()

