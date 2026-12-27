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
from scipy.optimize import brentq
g=read('B_candidates')
e=pd.concat([read(k+'_enrichment') for k in 'IB'])
m=pd.concat([read(k+'_model_hits') for k in 'IB'])
keys=['all','restricted','Bailey']
labels=['IntOGen','IntOGen restricted','Bailey et al.']
M=m.pivot(index=['network','seed'],columns=['resource','group'],values='hits').sort_index()
# S4b-d transcribed B and F columns in network/seed order
for k,bb,ff in zip(keys,[[7,7,6,5,3,4],[5,5,4,5,3,4],[9,11,10,9,6,6]],[[10,9,9,4,5,4],[6,6,7,4,5,4],[8,8,9,4,4,4]]):
 assert list(M[k].B)==bb and list(M[k].F)==ff
D=pd.DataFrame({l:M[k].F-M[k].B for k,l in zip(keys,labels)})
D.to_csv(o/'Supplementary_Table_S11_driver_hit_differences.csv')
print(D)
assert g.gene.nunique()==298 and g.networks.str.split(';').explode().value_counts().eq(100).all()
H=185
def dot(x,y,r,c,ec='none',lw=.6):ax.add_patch(Circle((x,y),r,fc=c,ec=ec,lw=lw,zorder=2))
nets=['CPDB','IREF','IREF_2015','MULTINET','PCNET','STRINGdb']
names=['CPDB','IRefIndex','IRefIndex 2015','Multinet','PCNet','STRINGdb']
g['hit']=g['all']|g.Bailey
g['prior']=g.in_ncg72|g.in_oncokb
g['code']=g.networks.map(lambda v:sum(2**(5-j) for j,n in enumerate(nets) if n in v.split(';')))
g=g.sort_values(['k_networks','code','hit'],ascending=False)
panel('a',2,4,'Six top-100 lists yield 298 distinct candidates')
t(123,4,'One column per gene',6,G,'right')
for j,n in enumerate(names+['Catalogue hit']):t(2,16+j*4.1+(j==6)*1.3,n,5.9,K,'left',j==6)
x=20
for k,rows in g.groupby('k_networks',sort=False):
 start=x
 for _,v in rows.iterrows():
  for j,n in enumerate(nets):box(x,14.15+4.1*j,.338,3.7,mix(P,.55+.075*k) if n in v.networks.split(';') else '#F0EFF4')
  box(x,40,.338,3.7,T if v.hit else '#EFF2F3');x+=.333
 line(start,12,x,12,G)
 t((start+x)/2,9.6,str(k),6,P,b=True)
 x+=.85
t(20,47,'Grouped by number of top-100 lists (6 to 1)',6,G,'left')
t(123,47,'IntOGen or Bailey: 33 genes',6,T,'right',1)
panel('b',128,4,'Cross-network recurrence')
for j,(k,v) in enumerate(g.groupby('k_networks')):
 y=11+j*4.55;t(130,y,k,6);box(134,y-1.5,len(v)*.216,3,mix(P,.55+.075*k));t(136+len(v)*.216,y,len(v),6,K,'left',1)
t(152,38.5,'Genes by number of lists',6,G)
t(152,44,'140 / 298 (47.0%)',6.9,P,b=True);t(152,48,'in at least two lists',6,G)
line(2,51,178,51)
panel('c',2,55,'Candidate genes are enriched in both driver catalogues')
for x,c,l in [(108,'white','Expected'),(131,P,'All 298'),(149,T,'Six-network coverage')]:
 dot(x,55,1,c,G if c=='white' else c);t(x+2,55,l,5.9,K,'left')
for x,l in [(17,'Catalogue'),(45,'Set size'),(83,'Observed vs expected hits'),(133,'Fold enrichment'),(167,'BH q')]:t(x,62,l,6.2,K,b=True)
for v in [0,5,10,15,20]:
 x=53+v*2.45;line(x,65,x,105);t(x,108,v,5.8,G)
for v in [1,3,5,7]:
 x=111+v*4.8;line(x,65,x,105,G if v==1 else L);t(x,108,str(v)+'×',5.8,G)
for i,k in enumerate(keys):
 y=70+i*14;t(2,y,labels[i],6.2,K,'left',1)
 if i:line(2,y-7,178,y-7)
 for j,n in enumerate([298,266]):
  v=e[(e.n==n)&(e.resource==k)].iloc[0];c=[P,T][j];z=y-2.8+j*5.6
  t(45,z,n,6.1,c,b=True)
  x=53+2.45*v.expected;u=53+2.45*v.hits
  line(x,z,u,z,mix(c,.6),1.3);dot(x,z,1,'white',G);dot(u,z,1.1,c)
  t(x-1.6,z,'%.2f'%v.expected,5.8,G,'right');t(u+1.7,z,int(v.hits),6.1,c,'left',1)
  u=111+v.fold*4.8;box(115.8,z-1.3,u-115.8,2.6,mix(c,.65));t(u+1,z,'%.2f×'%v.fold,6,c,'left',1)
  t(167,z,('%.2e'%v.q_two_8).replace('e-0','e−'),6.1)
line(2,112,178,112)
panel('d',2,116,'Network recurrence and catalogue support for all 33 matches')
t(178,116,'30 listed in NCG or OncoKB   ·   3 in neither',6.3,P,'right',1)
for j,l in enumerate(names+['IntOGen','Bailey et al.','NCG 7.2','OncoKB']):
 y=143.4+j*3.72+(j>=6)*1.3+(j>=8)*1.3;t(2,y,l,6,K,'left',j>=6)
x=23
for group,title,c in [(g['all']&~g.Bailey,'IntOGen only (16)',P),(g['all']&g.Bailey,'Both (5)',B),(~g['all']&g.Bailey,'Bailey only (12)',T)]:
 start=x
 for _,r in g[group].sort_values(['prior','k_networks','gene'],ascending=[True,False,True]).iterrows():
  if not r.prior:box(x-2.18,125,4.36,56,'#FFF2CE')
  t(x,133.2,r.gene,5.8,K,'center',not r.prior,rotation=90)
  for j,n in enumerate(nets):
   box(x-2,141.75+j*3.72,4,3.3,P if n in r.networks.split(';') else '#EFEDF4')
  for j,k in enumerate(['all','Bailey','in_ncg72','in_oncokb']):
   dot(x,167+3.72*j+(j>=2)*1.3,1.23,(T if j<2 else B) if r[k] else '#EAEDF1')
  x+=4.6
 box(start-2,120,x-start-.5,4,mix(c,.14));t((start+x)/2-2,122,title,6.1,c,b=True);x+=1.7
t(90,182.8,'Purple: top-100 membership     ·     Coloured circles: catalogue membership     ·     Gold shading: absent from both NCG and OncoKB',5.8,G)

name=str(o/'Fig4')
for ext in ['.pdf','.svg','.png']:fig.savefig(name+ext,dpi=300)
fig.savefig(name+'.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
audit_figure(fig,spec=spec,pdf_path=name+'.pdf')
im=Image.open(name+'.png');im.thumbnail((900,940));im.save(o/'preview.png')


