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
s=read('Supplementary_Table_S8');g=read('Supplementary_Table_S9');m=read('matched');h=read('perturbations')
ids=read('CPDB_selected');ar=np.load(d/'CPDB_all_test_arrays.npz')
da=ar['delta_p'][[list(ar['node_index']).index(i) for i in ids.node_index]]
assert len(m)==298 and len(h)==2510 and len(s)==469
assert np.allclose(s.iloc[:,4:7].mean(axis=1),s.mean_shap)
P='#67398F';T='#328D91';R='#DF6858';K='#20202A';G='#555766';L='#DEDFE7';B='#3386B7';Y='#F0BD43'
colors=dict(zip(['ncbi_summary','go_bp','go_mf'],[B,Y,R]))
rng=np.random.default_rng(3)
H=198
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
panel('a',2,4,'Text category effects')
for j,k in enumerate(['Summary','GO BP','GO MF']):t(25+15*j,10,k,6,K,b=True)
for i,n in enumerate(ids.gene):
 y=14+i*2.48+(i>=12)*.75
 box(2,y-.86,1.1,1.72,R if ids.label.iloc[i] else B);t(4,y,n,5.7,K,'left')
 for j,v in enumerate(da[i]):
  x=25+15*j
  box(x-7.3,y-1.14,14.6,2.28,mix(P if v>=0 else R,.04+.96*abs(v)/.55))
  if abs(v)>=.10:t(x,y,'%+.2f'%v,5.6,'white' if abs(v)>.33 else K)
for x,c,n in [(2,R,'Driver'),(13,B,'Negative')]:
 box(x,75,1.5,1.5,c);t(x+2.4,75.8,n,5.8,K,'left')
for i in range(100):box(34+i*.22,75,.23,1.5,mix(R if i<50 else P,abs(i-50)/50))
t(33,75.8,'−.55',5.5,G,'right');t(57,75.8,'+.55',5.5,G,'left')
t(32,79.6,'Δ probability (full − ablated)   ·   Labels for |Δ| ≥ 0.10',5.65,G)
panel('b',68,4,'Text perturbation effects')
for x,c,n in zip([113,140,160],colors.values(),['Summary','GO BP','GO MF']):
 box(x,3,2,2,c);t(x+3,4,n,6.1,K,'left')
for j,method in enumerate(['mask','delete']):
 x=77+j*51;t(x+23,11,method.title(),6.7,K,b=True)
 a=axes(x,15,46,51,method);a.set(xlim=(-.55,2.55),ylim=(-.48,.56))
 for v in [-.4,-.2,0,.2,.4]:a.axhline(v,c=G if v==0 else L,lw=.5,zorder=0)
 a.set_yticks([-.4,-.2,0,.2,.4])
 if j:a.set_yticklabels([])
 else:t(68.8,40,'Δ logit',6.4,rotation=90)
 for i,(k,c) in enumerate(colors.items()):
  v=h[(h.method==method)&(h.category==k)].delta_logit.values
  body=a.violinplot(v,[i],widths=.98,showextrema=False,bw_method=.2)['bodies'][0]
  vert=body.get_paths()[0].vertices;vert[:,0]=np.minimum(vert[:,0],i)
  body.set_facecolor(c);body.set_alpha(.8);body.set_edgecolor('none')
  a.scatter(i+rng.uniform(.09,.41,len(v)),v,s=1.6,color=c,alpha=.48,lw=0)
  q,r,u=np.percentile(v,[25,50,75]);a.plot([i,i],[q,u],lw=2,c=K);a.scatter(i,r,c='white',s=6,ec=K,lw=.5,zorder=5)
  t(x+(i+.55)*46/3.1,73.8,'%+.4f'%r,6.1,K,b=True)
 a.set_xticks(range(3),['Summary','GO BP','GO MF'])
t(73,73.8,'Median',5.7,G)
t(126,79.6,'1,255 units per intervention   ·   96 summaries, 697 GO BP and 462 GO MF units',6,G)
panel('c',2,85,'Phrase contributions to individual predictions')
t(177,85,'Top six by absolute mean   ·   Black lines show seed ranges',6,G,'right')
for j,(gene,net) in enumerate([('DDX5','CPDB'),('KAT2B','STRINGdb')]):
 x=3+j*89;zero=x+62;t(x,91,gene+'   /   '+net,6.8,P,'left',1)
 q=s[s.gene==gene];q=q.loc[q.mean_shap.abs().nlargest(6).index]
 for v in [-.1,0,.1,.2]:
  u=zero+v*104;line(u,93,u,130,G if not v else L);t(u,132.6,'%g'%v,5.8,G)
 for i,r in enumerate(q.itertuples()):
  y=96.2+i*6.08;v=r.mean_shap*104
  t(x,y,textwrap.fill(r.phrase.replace('mirna','miRNA').replace('dna','DNA'),40),5.9,K,'left',linespacing=1)
  box(zero+min(0,v),y-1.56,abs(v),3.12,colors[r.category])
  line(zero+r.min_shap*104,y,zero+r.max_shap*104,y,K,1.2)
t(90,136.5,'Mean Shapley value (logit units) across three permutation seeds',6.2,G)
panel('d',2,143,'Attribution stability')
nets=['CPDB','STRINGdb']
for x,c,l in [(3,P,'Stable sign'),(27,R,'Sign change')]:
 box(x,148,2,2,c);t(x+3,149,l,6,K,'left')
for i,n in enumerate(nets):
 z=g[g.network==n];num=z.same_sign_count.sum();den=z.features.sum();y=154+i*5
 t(2,y,n,6,K,'left');box(14,y-1.55,26,3.1,R);box(14,y-1.55,26*num/den,3.1,P)
 t(27,y,'%d/%d'%(num,den),5.8,'white',b=True);t(41,y,'%.1f%%'%(100*num/den),6,P,'left',True)
t(26,165,'Gene-level rank stability',6.3,K,b=True)
a=axes(12,169,39,20,'swarm')
a.set(xlim=(-.6,1.6),ylim=(.894,1.007));a.set_yticks([.9,.95,1]);a.set_xticks([0,1],nets)
a.grid(axis='y',color=L,lw=.45);a.set_axisbelow(True)
for i,n in enumerate(nets):
 vals=np.sort(g[g.network==n].pairwise_rho_median.values)[::-1];pts=[]
 for v in vals:
  for j in range(40):
   x=i+(-1)**j*((j+1)//2)*.044
   if all(((x-u)*17.72)**2+((v-y)*165)**2>.56 for u,y in pts):break
  pts.append((x,v))
 a.scatter(*zip(*pts),s=3.35,c=[P if not i else T],lw=0)
 med=np.median(vals);a.scatter(i+.43,med,s=8,marker='D',c=K,lw=0)
 t(12+39*(i+.6)/2.2,195.8,'%.3f'%med,6,K,b=True)
t(4,195.8,'Median',5.6,G,'left');t(2,179,'Spearman ρ',5.6,rotation=90)

panel('e',54,143,'Magnitude by sign stability')
a=axes(66,153,32,32,'magnitude');a.set_yscale('log');a.set_xlim(-.55,1.55)
v=s.iloc[:,4:7].abs().mean(axis=1)
a.set_ylim(v.min()*.65,.4);a.set_yticks([.0001,.001,.01,.1],['0.0001','0.001','0.01','0.1']);a.minorticks_off();a.grid(axis='y',color=L,lw=.5)
for i,c in enumerate([P,R]):
 z=v[s.same_sign_all_seeds==(i==0)]
 a.scatter(i+rng.uniform(-.29,.29,len(z)),z,s=4 if not i else 8,color=c,lw=0,alpha=.48 if not i else .9)
 a.plot([i-.34,i+.34],[z.median()]*2,c=K,lw=1.3)
 t(66+32*(i+.55)/2.1,192,'%.5f'%z.median(),6.2,c,b=True)
a.set_xticks([0,1],['Stable\n(n = 456)','Sign change\n(n = 13)'])
t(77,149,'Mean absolute Shapley value',6,G);t(81,195.7,'Group medians',5.7,G)
panel('f',101,143,'Masking and phrase attribution')
x=m.delta_logit;y=m.mean_shap
assert (x*y>0).sum()==203 and (x*y==0).sum()==0
t(140,149,'Same sign: 203/298 (68.1%)     ·     Spearman ρ = 0.359',6.2,P,b=True)
sel=(abs(x)<=.05)&(abs(y)<=.02)
for j,(l,r,b,u) in enumerate([(-.47,.14,-.125,.21),(-.05,.05,-.02,.02)]):
 a=axes(113,155,36,31,'full') if not j else axes(157,158,20,14,'zoom')
 a.set(xlim=(l,r),ylim=(b,u))
 for xx in [l,r]:
  for yy in [b,u]:
   a.add_patch(Rectangle((0,0),xx,yy,color='#EFE9F6' if xx*yy>0 else '#FDF0ED',lw=0))
 a.axhline(0,c=G,lw=.45);a.axvline(0,c=G,lw=.45)
 sub=m[sel] if j else m
 a.scatter(sub.delta_logit,sub.mean_shap,c=[colors[k] for k in sub.category],s=3.2 if j else 4,alpha=.8,lw=0)
 if j:
  a.set_xticks([-.05,0,.05],['−.05','0','.05']);a.set_yticks([-.02,0,.02],['−.02','0','.02']);a.tick_params(labelsize=6)
  t(167,155,'Zoom (n = %d)'%sel.sum(),5.9,K,b=True)
 else:
  a.set_xticks([-.4,-.2,0,.1]);a.set_yticks([-.1,0,.1,.2])
  a.add_patch(Rectangle((-.05,-.02),.1,.04,fc='none',ec=K,ls='--',lw=.65,zorder=5))
t(102,170,'Summed Shapley value',6,rotation=90);t(131,194,'Masked unit Δ logit',6.1)
t(165,179,'Full plot by quadrant',5.9,K,b=True)
for i,sy in enumerate([1,-1]):
 for j,sx in enumerate([-1,1]):
  n=((x*sx>0)&(y*sy>0)).sum();c=P if sy*sx>0 else '#BC493D'
  xx=152+j*13.5;yy=181+i*7.9
  box(xx,yy,13,7.4,mix(c,.11));t(xx+6.5,yy+2.2,n,6.3,c,b=True);t(xx+6.5,yy+5.3,'%.1f%%'%(n/2.98),5.6,K)

name=str(o/'Fig3')
for ext in ['.pdf','.svg','.png']:fig.savefig(name+ext,dpi=300)
fig.savefig(name+'.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
audit_figure(fig,spec=spec,pdf_path=name+'.pdf')
im=Image.open(name+'.png');im.thumbnail((940,1050));im.save(o/'preview.png')


from matplotlib.transforms import Bbox
for lab,l,r in [('d',0,52),('e',52,99),('f',99,180),('def',0,180)]:
 bounds=Bbox.from_extents(l/25.4,0,r/25.4,185*58/198/25.4)
 for ext in ['svg','pdf','png']:fig.savefig(o/('Fig3'+lab+'.'+ext),bbox_inches=bounds,dpi=300)
