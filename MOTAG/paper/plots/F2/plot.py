import matplotlib
matplotlib.use('Agg')
from nature_style import new_figure,audit_figure
from matplotlib.patches import Circle,Rectangle,Polygon
from pathlib import Path
import pandas as pd,numpy as np,logging
from zipfile import ZipFile
from lxml import etree as E
from PIL import Image
logging.getLogger('fontTools').setLevel(logging.ERROR)
o=Path(__file__).parent;d=o/'data'
b=pd.read_csv(d/'benchmark.csv',index_col=0).applymap(lambda s:float(s.split()[0]))
base=b.drop('MOTAG');diff=(b.loc['MOTAG']-base.max())*100
pd.DataFrame(dict(best=base.idxmax(),reference=base.max(),MOTAG=b.loc['MOTAG'],gain_pp=diff.round(2))).to_csv(d/'gains.csv')
seed,abl,sh=[pd.read_csv(d/('motag%d.csv'%i),index_col=0) for i in [2,3,4]]
if not (d/'factor.csv').exists():pd.DataFrame([[10.85,.19,11.04],[12.77,.19,12.95]],columns=['node','edge','total'],index=sh.index).to_csv(d/'factor.csv')
fac=pd.read_csv(d/'factor.csv',index_col=0)
P='#67398F';T='#328D91';R='#D65C50';K='#20202A';G='#555766';L='#DFDFE6';W='white';Y='#F1BE47'
fig,spec=new_figure(height_mm=185,constrained=False)
def panel(k,x,y,l):
 global ax
 ax=fig.add_axes([0,0,1,1],frameon=False);ax.axis('off');ax.set(xlim=(0,180),ylim=(185,0));ax.set_gid('Panel_'+k)
 t(x,y,k,9,K,'left',True);t(x+5,y,l,6.9,K,'left',True)
def t(x,y,v,s=6.5,c=K,a='center',bold=False,**kw):ax.text(x,y,str(v),fontsize=s,color=c,ha=a,va='center',weight='bold' if bold else 'normal',**kw)
def line(x,y,u,v,c=L,w=.55,ls='-'):ax.plot([x,u],[y,v],lw=w,c=c,ls=ls,zorder=1)
def dot(x,y,c,r=.92,e='none'):ax.add_patch(Circle((x,y),r,fc=c,ec=e,lw=.65,zorder=2))
def box(x,y,w,h,c):ax.add_patch(Rectangle((x,y),w,h,fc=c,ec='none'))
def key(x,y,l,c):dot(x,y,c);t(x+2,y,l,6.5,K,'left')
panel('a',2,4,'AUPRC across six interaction networks')
theta=np.arange(6)*np.pi/3
def ring(v):
 r=(np.array(v)-.65)*100
 return np.c_[44+r*np.sin(theta),36-r*np.cos(theta)]
for v in [.7,.75,.80,.85,.90]:ax.add_patch(Polygon(ring(v),fc='none',ec=L,lw=.55))
for (x,y),n in zip(ring(.90),b.columns):
 line(44,36,x,y);t(x+(2 if x>45 else -2 if x<43 else 0),y+(-2.8 if y==11 else 2.8 if y==61 else 0),n.replace('_2015','\n2015'),6.5,K,'left' if x>45 else 'right' if x<43 else 'center')
colors=[T,R,'#917EB5','#C18C28','#78838E','#3574B3',P]
for i,(n,v) in enumerate(b.iterrows()):
 c=colors[i];ls=['-','-','--',':','--','-.','-'][i]
 ax.add_patch(Polygon(ring(v),fc='#67398f14' if i==6 else 'none',ec=c,lw=1.65 if i==6 else .86,ls=ls))
 if i==6:
  for x,y in ring(v):dot(x,y,P,.84,W)
 j=[1,2,6,4,5,3,0][i];x=6+21*(j%4);y=68+j//4*4
 line(x,y,x+5,y,c,1.6 if i==6 else 1,ls);t(x+6,y,n,6.5,c if i==6 else K,'left',i==6)
for v in [.7,.80,.9]:t(44+(v-.65)*50,36-(v-.65)*75,'%.2f'%v,5.6,G,bbox=dict(fc=W,ec='none',pad=.05))
t(69,72,'0.65–0.90',6,G)
panel('b',92,4,'MOTAG versus the best baseline per network')
t(94,11,'Network',6.5,G,'left',True);t(120,11,'Baseline',6.5,G,'left',True)
for i in [-2,0,2,4,6,8]:
 x=147+i*3.1;line(x,14,x,58,G if not i else L);t(x,61,i,6,G)
for i,(n,v) in enumerate(diff.items()):
 y=17+i*7.5;c=P if v>0 else R
 t(94,y,n,6.4,K,'left');t(120,y,base.idxmax()[n],6.4,G,'left')
 x=147+v*3.1;line(147,y,x,y,c,1.45);dot(x,y,c,1.05)
 t(x+1.6 if v>0 else 149,y,'%+.2f'%v,6.4,c,'left',True)
t(156,65,'ΔAUPRC (percentage points)',6.4,G)
t(94,71,'Macro-average',6.6,K,'left',True);t(115,71,'MOTAG 0.8560    ·    MTGCN 0.8029    ·    +5.31 pp',6.5,P,'left',True)
panel('c',2,80,'Modality and fusion controls on CPDB')
for v in [.7,.75,.8,.85,.9]:
 y=117-138*(v-.7);line(15,y,87,y);t(13,y,'%.2f'%v,6,G,'right')
t(4,103,'AUPRC',6.5,K,rotation=90)
for i,(n,row) in enumerate(seed.iterrows()):
 x=23+i*18;c=[G,T,'#397DB0',P][i];y=117-138*(row.Mean-.7)
 line(x-6,y,x+6,y,c,1.3)
 for j,v in enumerate(row.iloc[:3]):dot(x+3*(j-1),117-138*(v-.7),c,1,W)
 t(x,86,'%.4f'%row.Mean,6.6,c,bold=True);t(x,121,n,6.4,c,bold=i==3)
t(48,127,'Dots, three seed means     |     Lines, overall mean     |     Edge gate off',6.2,G)
from matplotlib.colors import LinearSegmentedColormap
o=Path(__file__).parent
data=pd.read_csv(o/'data/pairs.csv')
assert np.allclose(data.delta_pp,100*(data.MOTAG-data.concat))
M=data.pivot(index='seed',columns='fold',values='delta_pp')
assert M.shape==(3,5) and M.count().sum()==15
cm=LinearSegmentedColormap.from_list('gain',[R,'#fffafa',P])

mode='Heatmap'
if True:
 ax=fig.add_axes([91/180,57.8/185,88/180,50/185]);ax.axis('off');ax.set(xlim=(0,88),ylim=(50,0));ax.set_gid('Panel_d')
 t(1,2.8,'d',9,K,'left',True);t(6,2.8,'Fusion under identical inputs',6.9,K,'left',True)
 t(86,2.8,'CPDB',6.5,G,'right',True)
 for j,c in enumerate(['#DF8A8D',T,R]):
  for i in range(3):box(3+i*1.5,7+j*1.55,1.25,1.3,c)
 t(9,9.3,'Three omics',6,K,'left')
 for j in range(3):box(24,7.1+j*1.6,4-j*.45,1,P)
 t(29,9.3,'Text',6,K,'left')
 pts=[(37,8),(39,10.8),(41,7.5),(42,11)]
 for i,j in [(0,1),(1,2),(1,3),(2,3)]:line(*pts[i],*pts[j],G)
 for x,y in pts:dot(x,y,G,.64)
 t(43.5,9.3,'PPI',6,K,'left')
 line(49,9.3,52,9.3,G);line(52,7,52,11.6,G)
 for y,label,c,v in [(7,'Concatenation',G,data.concat.mean()),(11.6,'MOTAG',P,data.MOTAG.mean())]:
  ax.annotate('',(58,y),(51.3,y),arrowprops=dict(arrowstyle='-|>',color=G,lw=.6,mutation_scale=6))
  t(59,y,label,6.0,c,'left',True);t(85,y,'%.4f'%v,6.4,c,'right',True)
 line(2,15,86,15)
 if mode=='Heatmap':
  t(2,18,'ΔAUPRC (pp)',6,K,'left',True)
  for j in range(5):t(22+11*j,18,'Fold '+str(j+1),6,G)
  t(80,18,'Mean',6,G,bold=True)
  for i,(seed,row) in enumerate(M.iterrows()):
   y=23+6.3*i;t(2,y,'Seed '+str(seed),5.9,K,'left')
   for j,v in enumerate(row):
    x=22+11*j;box(x-5.3,y-2.98,10.6,5.96,cm(.5+v/10))
    t(x,y,('%+.2f'%v).replace('-','−'),6.4,W if v>3 else K,bold=v<0)
   t(80,y,'%+.2f'%row.mean(),6.4,P,bold=True)
  line(73,20,73,38.5)
  t(44,41.3,'MOTAG − Concat   ·   Purple: gain      Coral: loss',6,G)
 else:
  Ypos=lambda v:38-(v-.83)*225
  for v in [.84,.86,.88,.90]:
   y=Ypos(v);t(9,y,'%.2f'%v,5.7,G,'right')
   for x in [13,38,63]:line(x,y,x+20,y)
  t(2,29,'AUPRC',5.7,G,rotation=90)
  for i,(s,rows) in enumerate(data.groupby('seed')):
   x=16+25*i;t(x+7,18,'Seed '+str(s),6.2,K,bold=True)
   for r in rows.itertuples():
    c=P if r.delta_pp>0 else R
    a,b=Ypos(r.concat),Ypos(r.MOTAG)
    line(x,a,x+14,b,c,.85,'-' if c==P else '--');dot(x,a,W,.68,c);dot(x+14,b,c,.73)
   t(x,40,'Concat',5.7,G);t(x+14,40,'MOTAG',5.7,P)
 line(2,44,86,44)
 t(22,47,'%d/15 pairs favor MOTAG'%(data.delta_pp>0).sum(),6.5,P,bold=True)
 t(65,47,'Mean ΔAUPRC  %+.2f pp'%data.delta_pp.mean(),6.5,K,bold=True)
panel('e',2,135,'Component ablations in a single training run')
key(5,141,'CPDB',T);key(24,141,'STRINGdb',R)
for j in range(0,17,4):
 x=39+j*2.85;line(x,145,x,176,G if not j else L);t(x,178.5,j,6,G)
for i,(n,v) in enumerate(abl.iterrows()):
 y=146+i*4.05;t(3,y,['Both text paths','Node text injection','Branch normalization','Classifier GCN','Text gate','Adaptive fusion','Encoder GCN','Edge reweighting'][i],6.4,K,'left')
 x,u=39+v.values*2.85;line(x,y-.83,u,y+.83,'#B6B7C1',1);dot(x,y-.83,T,.81);dot(u,y+.83,R,.81)
t(59,182.5,'AUPRC decrease from full model (pp)',6.5,G)
panel('f',92,135,'Gene–text permutation controls')
key(95,141,'Permutations (10)',T);line(126,139.6,126,142.4,P,1.5);t(128,141,'Observed',6.5,K,'left')
def diamond(x,y):ax.add_patch(Polygon([(x-1,y),(x,y-1),(x+1,y),(x,y+1)],fc=W,ec=K,lw=.75,zorder=4))
diamond(148,141);t(150,141,'Permutation mean',6.3,K,'left')
def fx(v):return 112+(v-.7)*300
for v in [.7,.75,.8,.85,.9]:
 x=fx(v);line(x,145,x,175);t(x,178,'%.2f'%v,6,G)
for i,(n,v) in enumerate(sh.iterrows()):
 y=153+14*i;t(94,y,n,6.5,K,'left');x=fx(v.Original);u=fx(v.Mean)
 line(u,y,x,y,G,.6,'--');line(x,y-3,x,y+3,P,1.7);t(x,y-5,'%.4f'%v.Original,6.4,P,bold=True)
 for j,val in enumerate(v.iloc[2:]):dot(fx(val),y+(j-4.5)*.83,T,.69,W)
 t((x+u)/2,y-2.7,'−%.2f pp'%((v.Original-v.Mean)*100),6.5,K,bold=True)
 diamond(u,y);t(u,y+5.8,'%.4f'%v.Mean,6.2,T)
t(142,182.5,'AUPRC',6.5,G)
name=str(o/'Fig2')
for ext in ['.pdf','.svg','.png']:fig.savefig(name+ext,dpi=300)
fig.savefig(name+'.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
audit_figure(fig,spec=spec,pdf_path=name+'.pdf')

im=Image.open(name+'.png');im.thumbnail((780,810));im.save(o/'preview.png')
fig,spec=new_figure(width='single',height_mm=54,constrained=False)
ax=fig.add_axes([0,0,1,1]);ax.axis('off');ax.set(xlim=(92,180),ylim=(130,76))
t(136,80,'Text contributions across three training seeds',6.9,K,bold=True)
key(95,87,'Node text',P);key(118,87,'Edge increment',Y)
for i in range(0,15,2):
 x=111+4.5*i;line(x,91,x,117);t(x,120,i,6,G)
for i,(n,v) in enumerate(fac.iterrows()):
 y=98+i*14;t(94,y,n,6.5,K,'left')
 box(111,y-2.6,v.node*4.5,5.2,P);box(111+v.node*4.5,y-2.6,v.edge*4.5,5.2,Y)
 t(112+v.node*2.25,y,'Node  +%.2f'%v.node,6.6,W,bold=True)
 t(112+v.total*4.5,y,'+%.2f'%v.total,6.5,P,'left',True)
 t(111+v.node*4.5,y-4.7,'Edge +%.2f'%v.edge,6.3,'#87621B')
t(143,126,'AUPRC gain over no text (pp)',6.5,G)
name=str(o/'FigS26')
for ext in ['.pdf','.svg','.png']:fig.savefig(name+ext,dpi=300)
fig.savefig(name+'.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
audit_figure(fig,spec=spec,pdf_path=name+'.pdf')
