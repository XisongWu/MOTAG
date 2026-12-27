from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from nature_style import new_figure,audit_figure
import numpy as np,pandas as pd,logging,textwrap
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb
from PIL import Image
logging.getLogger('fontTools').setLevel(logging.ERROR)
o=Path(__file__).parent;d=o/'data'
def read(n):return pd.read_csv(next(d.glob(n+'*.csv')))
P='#67398F';T='#328D91';R='#DF6858';K='#20202A';G='#555766';L='#DEDFE7';B='#3386B7';Y='#F0BD43'
colors=dict(zip(['ncbi_summary','go_bp','go_mf'],[B,Y,R]))
rng=np.random.default_rng(3)
H=185
fig,spec=new_figure(height_mm=185,constrained=False)
def axes(x,y,w,h,name):
 a=fig.add_axes([x/180,1-(y+h)/H,w/180,h/H]);a.set_gid(name)
 a.tick_params(labelsize=6,length=0,pad=2,colors=G)
 for sp in a.spines.values():sp.set_visible(False)
 return a
def panel(k,x,y,title):
 global ax
 ax=axes(0,0,180,H,'Panel_'+k);ax.set(xlim=(0,180),ylim=(H,0));ax.axis('off')
 t(x,y,k,9,K,'left',1);t(x+5,y,title,6.9,K,'left',1)
def t(x,y,v,z=6.2,c=K,a='center',b=False,**kw):ax.text(x,y,str(v),fontsize=z,color=c,ha=a,va='center',weight='bold' if b else 'normal',**kw)
def box(x,y,w,h,c):ax.add_patch(Rectangle((x,y),w,h,fc=c,ec='none'))
def line(x,y,u,v,c=L,l=.5):ax.plot([x,u],[y,v],color=c,lw=l)
def mix(c,q):return 1-(1-np.array(to_rgb(c)))*q
from matplotlib.patches import Circle,Polygon
from statsmodels.stats.multitest import multipletests
g=read('integrated31').merge(read('joint31'),on='gene',validate='one_to_one').sort_values(['any_resource','median_rank','gene']).set_index('gene')
s=read('stable');raw=pd.read_csv(d/'with_controls.csv.gz')
raw['sig']=multipletests(raw.p,method='fdr_bh')[1]<.05
cnt=raw.groupby('gene').sig.sum()
for k in ['target','control']:s[k+'_hits']=s[k].map(cnt)
u=s.control_hits.values;v=s.target_hits.values
assert len(s)==29 and round(u.mean(),2)==30.76 and round(v.mean(),2)==40.38
rnd=np.random.default_rng(42);rnd.choice([-1.,1.],(10000,293))
pval=(1+(abs(rnd.choice([-1.,1.],(10000,29))@(v-u)/29)>=abs((v-u).mean())-1e-12).sum())/10001
assert round(pval,3)==.382
s.to_csv(o/'pairs.csv',index=False)
g['hits']=g.up+g.down
assert len(g)==31 and g.any_resource.sum()==18 and g.hits.sum()==1367
g.to_csv(o/'evidence.csv')
def dot(x,y,r,c,e='none'):ax.add_patch(Circle((x,y),r,fc=c,ec=e,lw=.55,zorder=2))
def X(i):return 32+i*4.7+1.7*(i>=13)
panel('a',2,3.5,'Top-100 ranks across six runs')
t(178,3.5,'31 of 298 candidates   ·   Darker purple indicates a higher rank',6,G,'right')
for i,j,l,c in [(0,12,'No driver catalogue match (13)',P),(13,30,'At least one driver catalogue match (18)',T)]:
 box(X(i)-2.2,7,X(j)-X(i)+4.4,4.3,mix(c,.14));t((X(i)+X(j))/2,9.1,l,6.3,c,b=True)
ranks=[n+'_'+str(seed) for n in ['CPDB','STRINGdb'] for seed in [42,2026,3407]]
assert (g[ranks].max(axis=1)<=100).all() and np.allclose(g[ranks].median(axis=1),g.median_rank)
for i,(n,r) in enumerate(g.iterrows()):
 x=X(i);t(x,18.1,n,6,P if n in ['FN1','EPHA2','RUNX2','BMP2','ATF2'] else K,b=n in ['FN1','EPHA2','RUNX2','BMP2','ATF2'],rotation=90)
 for j,k in enumerate(ranks):
  y=26+j*3.42+.8*(j>=3);val=r[k]
  box(x-2.23,y-1.59,4.46,3.18,mix(P,1-.009*val));t(x,y,int(val),5.6,'white' if val<42 else K)
 t(x,47.7,'%g'%r.median_rank,5.5,P)
for j,k in enumerate(ranks):t(27,26+j*3.42+.8*(j>=3),k.split('_')[1],5.8,G,'right')
for y,l in [(29.5,'CPDB'),(40.5,'STRINGdb'),(47.7,'Median rank')]:t(2,y,l,6.1,K,'left',1)
panel('b',2,53,'Evidence profiles')
t(178,53,'Same gene order as in a     ·     9 of 13 unmatched genes have intervention studies',6,P,'right',1)
labels=['NCG 7.2','OncoKB','IntOGen','Bailey et al.','Pathways in cancer','Core matrisome','EMT','Fibroblast: BRCA','HNSC','LUAD','DepMap','Literature','CTD: GO BP','CTD: KEGG','GDSC2 hits']
cols=['in_ncg72','in_oncokb','IntOGen','Bailey','KEGG_PATHWAYS_IN_CANCER','NABA_CORE_MATRISOME','HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION']
def yy(j):return 57+j*3.15+sum(.8 for k in [4,7,10,12,14] if j>=k)
for j,l in enumerate(labels):
 y=yy(j);t(2,y,l,5.8,K,'left')
 for i,(n,r) in enumerate(g.iterrows()):
  x=X(i)
  if j<4:dot(x,y,1.12,T if r[cols[j]] else '#E6ECF0')
  elif j<7:box(x-2.15,y-1.37,4.3,2.74,[B,T,R][j-4] if r[cols[j]] else '#F0EEF4')
  elif j<10:
   val=r['fibroblast_'+l.split()[-1]]
   if pd.isna(val):t(x,y,'–',6,G)
   else:box(x-2.15,y-1.4,4.3,2.8,mix(P if val>0 else R,min(abs(val)/6,1)))
  elif j==10:t(x,y,'–' if not r.testable else '+' if r.validation_q<.05 else 'ns',5.7,P if r.validation_q<.05 else G,b=r.validation_q<.05)
  elif j==11:
   box(x-2.15,y-1.4,4.3,2.8,dict(A='#E6DAF1',B='#DCEFF0',C='#FDEABC')[r.grade]);t(x,y,r.grade,5.6)
  elif j<14:
   val=int(r.GO_top15 if j==12 else r.KEGG_top15)
   box(x-2.15,y-1.42,4.3,2.84,mix(Y,min(val/4,1)) if val else '#F4F5F7')
   if val:t(x,y,val,5.6)
  else:t(x,y,r.hits,5.6,K)
line(90.5,55,90.5,107,G)
t(2,109.5,'Fibroblast log2 ratio',5.6,G,'left')
for i in range(50):box(32+i*.48,108.7,.49,1.6,mix(R if i<25 else P,abs(i-25)/25))
t(30.8,109.5,'−6',5.5,G,'right');t(57,109.5,'+6',5.5,G,'left')
t(64,109.5,'DepMap: + q < 0.05, ns non-significant, – untested     ·     CTD: shared top-15 terms per library',5.7,G,'left')
line(2,112,178,112)
panel('c',2,116,'Catalogue and CTD overlap')
a=g.any_resource.astype(int)*4+(g.GO_top15>0)*2+(g.KEGG_top15>0)*1
assert ((a>0)&(a<4)).sum()==6
for i,k in enumerate([4,6,5,7,2,1,3,0]):
 x=26+i*7.5;n=(a==k).sum();c=T if k>=4 else P if k else '#98A2AB'
 box(x-2.3,135-n*1.42,4.6,n*1.42,c);t(x,133.3-n*1.42,n,6,c,b=True)
 ys=[138+j*3.6 for j,vv in enumerate([4,2,1]) if k&vv]
 if ys:line(x,min(ys),x,max(ys),c,1)
 for j in range(3):dot(x,138+j*3.6,1.09,c if 138+j*3.6 in ys else L)
for j,l in enumerate(['Catalogue','CTD GO BP','CTD KEGG']):t(2,138+j*3.6,l,5.9,K,'left')
t(41,149.7,'6 of 13 catalogue-unmatched genes have CTD support',6,P,b=True)
panel('d',86,116,'Drug associations by direction')
t(177,116,'1,367 hits',6,K,'right',1)
t(104,121,'Lower IC50 (135)',6,T,'left',1);t(141,121,'Higher IC50 (1,232)',6,R,'left',1)
for i,(n,r) in enumerate(g.nlargest(8,'hits').iterrows()):
 y=125+3.37*i;t(86,y,n,5.8,K,'left')
 for x,c,val,lim in [(104,T,r.down,20),(141,R,r.up,200)]:
  box(x,y-1,27,2,'#F2F3F6');box(x,y-1,27*val/lim,2,c);t(x+34,y,val,5.7,K,'right')
t(104,152,'0–20 drug IDs',5.6,G,'left');t(141,152,'0–200 drug IDs',5.6,G,'left')
line(2,154,178,154)
panel('e',2,158,'Selected expression–drug associations')
for v0 in [-1.5,-1,-.5,0,.5]:
 x=68+18*v0;line(x,162,x,177,G if not v0 else L);t(x,179.4,'%g'%v0,5.6,G)
for j,n in enumerate(['EPHA2','FN1','RUNX2']):
 r=g.loc[n];y=164+5.2*j;c=T if r.beta<0 else R
 t(2,y,n,6,K,'left',1);t(13,y,r.drug,5.8,K,'left');t(37,y,int(r.n),5.6,G,'right')
 line(68+18*r.low,y,68+18*r.high,y,c,1.1);dot(68+18*r.beta,y,.95,c)
 t(80,y,'%+.2f [%+.2f, %+.2f]'%(r.beta,r.low,r.high),5.7,c,'left',1)
t(35,160.8,'n',5.6,G);t(59,183,'Change in log IC50 per SD of expression (95% CI)',5.8,G)
panel('f',109,158,'Matched drug counts')
aa=axes(119,162,29,16,'pairs');aa.set(ylim=(-9,max(max(u),max(v))+10),xlim=(-.12,1.12))
aa.set_xticks([0,1],['Control','Stable']);aa.set_yticks([0,50,100,150] if max(max(u),max(v))>=150 else [0,50,100])
for h,j in zip(u,v):
 aa.plot([0,1],[h,j],lw=.5,c='#BAC3CF');aa.scatter([0,1],[h,j],c=[T,P],s=4,lw=0,zorder=3)
aa.scatter([0,1],[u.mean(),v.mean()],marker='D',s=11,c=K,zorder=4)
for i,txt in enumerate(['29 pairs','Means: 30.76 vs 40.38','Permutation P = 0.382']):t(153,165+i*5,txt,5.8,K,'left',i==2)
name=str(o/'Fig6')
for ext in ['.pdf','.svg','.png']:fig.savefig(name+ext,dpi=300)
fig.savefig(name+'.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
audit_figure(fig,spec=spec,pdf_path=name+'.pdf')
im=Image.open(name+'.png');im.thumbnail((970,1000));im.save(o/'preview.png')

