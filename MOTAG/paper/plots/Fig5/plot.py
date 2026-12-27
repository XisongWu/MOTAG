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
H=219
fig,spec=new_figure(height_mm=185,constrained=False)
def axes(x,y,w,h,name):
 a=fig.add_axes([x/180,1-(y+h)/H,w/180,h/H]);a.set_gid(name)
 a.tick_params(labelsize=6,length=0,pad=2,colors=G)
 for sp in a.spines.values():sp.set_visible(False)
 return a
def panel(k,x,y,title):
 global ax
 ax=axes(0,0,180,H,'Panel_'+k);ax.set(xlim=(0,180),ylim=((185 if k in "fg" else H),(-34 if k in "fg" else 0)));ax.axis('off')
 t(x,y,k,9,K,'left',1);t(x+5,y,title,6.9,K,'left',1)
def t(x,y,v,z=6.2,c=K,a='center',b=False,**kw):ax.text(x,y,str(v),fontsize=z,color=c,ha=a,va='center',weight='bold' if b else 'normal',**kw)
def box(x,y,w,h,c):ax.add_patch(Rectangle((x,y),w,h,fc=c,ec='none'))
def line(x,y,u,v,c=L,l=.5):ax.plot([x,u],[y,v],color=c,lw=l)
def mix(c,q):return 1-(1-np.array(to_rgb(c)))*q
from matplotlib.patches import Circle,Polygon
k='KEGG_PATHWAYS_IN_CANCER KEGG_MAPK_SIGNALING_PATHWAY NABA_CORE_MATRISOME KEGG_ECM_RECEPTOR_INTERACTION KEGG_FOCAL_ADHESION REACTOME_EXTRACELLULAR_MATRIX_ORGANIZATION HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION'.split()
a=read('all');z=read('delta');m=read('embedding');h=read('patient_scores').query("split=='validation'")
stable=set(read('integrated31').gene)
cases=['FN1','EPHA2','RUNX2']
v=a[a.n==298].set_index('term').loc[k];w=a[a.n==266].set_index('term').loc[k]
assert len(stable)==31 and len(m)==3527 and list((m[cases]>0).sum())==[573,41,151]
sets=[set(s.split(';')) for s in v.genes]
assert list(map(len,sets))==list(v.hits)
labs=['Pathways in cancer','MAPK signalling','Core matrisome','ECM–receptor interaction','Focal adhesion','ECM organization','Epithelial–mesenchymal transition']
D=z.pivot(index='term',columns=['net','seed'],values='top100_FB').loc[k]
assert (z.top100_F-z.top100_B==z.top100_FB).all()
def dot(x,y,r,c,e='none'):ax.add_patch(Circle((x,y),r,fc=c,ec=e,lw=.55,zorder=3))
def grad(x,y,c,lo,hi):
 for i in range(40):box(x+i*.45,y-.8,.46,1.6,mix(c,.14+.86*i/39))
 t(x-1,y,lo,5.6,G,'right');t(x+19,y,hi,5.6,G,'left')
panel('a',2,3.5,'Matched pathway enrichment')
t(56,3.5,'298 genes',6);dot(48,3.5,.93,P);ax.scatter(66,3.5,marker='D',s=9,facecolors='white',edgecolors=T);t(68,3.5,'266 covered by all networks',5.8,K,'left')
for j in range(5):
 x=45+j*9.6;line(x,12,x,40);t(x,42.7,2**j,5.7,G)
t(64,8,'Fold enrichment',6,G);t(94,8,'Hits',6,G)
for i,r in enumerate(v.itertuples()):
 y=14+i*4.35
 box(2,y-1.7,.8,3.4,[B,B,T,T,T,T,R][i]);t(4,y,labs[i],5.85,K,'left')
 x=45+9.6*np.log2(r.fold);q=45+9.6*np.log2(w.fold.iloc[i])
 dot(x,y-.48,.24*np.sqrt(r.hits),mix(P,.28+.72*(-np.log10(r.q_joint))/33))
 ax.scatter(q,y+.76,marker='D',s=10,facecolors='white',edgecolors=T,lw=.7,zorder=4)
 t(94,y,r.hits,6.1,K,b=True)
t(3,46,'Circle area: hits',5.9,G,'left');t(54,46,'−log10(BH q)',6,G);grad(67,46,P,0,33)
panel('b',102,3.5,'Change in top-100 hits with text')
for j,n in enumerate(['CPDB','STRINGdb']):
 t(116+31*j,7.2,n,6.1,P,b=True)
for j,(_,seed) in enumerate(D.columns):
 x=106.5+9.5*j+2.5*(j//3);t(x,10.2,seed,5.6,G)
 for i,val in enumerate(D.iloc[:,j]):
  y=14+i*4.35;box(x-4.6,y-2,9.2,4,mix(P if val>0 else R,.1+.9*abs(val)/24) if val else '#EFEFF3')
  t(x,y,('%+d'%val if val else '0'),6,'white' if val>=15 else K,b=not i)
t(169,9,'Positive',5.8,G)
for i,row in enumerate(D.values):t(169,14+i*4.35,str(sum(row>0))+'/6',6,P if not i else K,b=not i)
t(138,45.7,'Full model − no text   ·   Rows follow panel a',6,G)
line(2,49,178,49)
panel('c',2,53,'Pathway membership and fibroblast expression in 18 of 31 stable candidates')
m=pd.read_csv(d/'cells5.csv',index_col=0)
cases=['FN1','COL1A2','COL5A1']
count=lambda n:sum(n in S for S in sets)
genes=sorted(stable&set.union(*sets),key=lambda n:(-count(n),n))
assert len(genes)==18
r=read('integrated31').set_index('gene').loc[genes]
q=r[['fibroblast_'+c for c in ['BRCA','HNSC','LUAD']]]
q.join(pd.DataFrame({l:[int(n in S) for n in genes] for S,l in zip(sets,labs)},index=genes)).to_csv(o/'membership.csv')
t(3,60,'Gene sets per gene',6,G,'left')
for i,l in enumerate(labs):t(2,76+i*3.25,l,5.8,K,'left')
for i,c in enumerate(['BRCA','HNSC','LUAD']):t(2,100+i*3.5,c,6,G,'left')
for j,n in enumerate(genes):
 x=46+7.31*j
 box(x-2,63-count(n)*.85,4,count(n)*.85,P if n in cases else T)
 t(x,62-count(n)*.85,count(n),5.6,G)
 if n in cases:box(x-3.4,63.5,6.8,10.4,'#EFE8F6')
 t(x,68.7,n,5.6,P if n in cases else K,'center',n in cases,rotation=90)
 for i,S in enumerate(sets):box(x-3.45,74.55+i*3.25,6.9,2.9,[B,B,T,T,T,T,R][i] if n in S else '#EAEEF3')
 for i,val in enumerate(q.loc[n]):
  y=100+i*3.5
  box(x-3.45,y-1.6,6.9,3.2,mix(P if val>0 else R,min(abs(val)/11,1)) if pd.notna(val) else L)
  t(x,y,('%.1f'%val).replace('-0.0','0.0') if pd.notna(val) else 'NA',5.6,'white' if abs(val)>6 else K)
t(3,111,'Fibroblast / malignant expression (log2 ratio)',5.9,G,'left')
t(176,53,'Purple labels: expression examples',5.8,P,'right')
t(176,111,'Coloured tiles indicate gene-set membership above the three expression rows',5.7,G,'right')
line(2,114,178,114)
panel('d',2,118,'Cell types in CID3963')
panel('e',65,118,'Expression in the same cells')
classes=['T-cells','Myeloid','Cancer Epithelial','Endothelial','PVL','CAFs','Normal Epithelial']
cols=[B,Y,P,T,'#95624B',R,'#343F57']
for i,(l,c) in enumerate(zip(classes,cols)):
 dot(36,125+i*4,.88,c);t(38,125+i*4,l+' (%d)'%sum(m.celltype_major==l),5.55,K,'left')
sel=m.u.between(-5.8,-1.3)&m.v.between(-.7,4.7)
assert sel.sum()==182
t(36,156,'Full view',6,G,'left');t(36,159.5,'3,527 cells',6,K,'left',1)
t(36,166,'Boxed region',6,G,'left');t(36,169.5,'182 cells',6,K,'left',1)
t(142,118,'log1p per 10,000',5.8,G,'right');grad(148,118,P,0,6)
for i,n in enumerate(['celltype_major']+cases):
 x=[2,65,104,143][i]
 if i:t(x+16,123,n+'  (%d detected)'%sum(m[n]>0),6.1,P,b=True)
 for j,sub in enumerate([m,m[sel]]):
  aa=axes(x,125+25*j,32,23,'view_'+str(j)+n);aa.set_aspect('equal')
  aa.set_xticks([]);aa.set_yticks([])
  if j:
   aa.set(xlim=(-5.8,-1.3),ylim=(-.7,4.7))
   for sp in aa.spines.values():sp.set_visible(True);sp.set_color('#A7ADB8');sp.set_linewidth(.4)
  else:aa.add_patch(Rectangle((-5.8,-.7),4.5,5.4,fc='none',ec=K,lw=.65,ls='--',zorder=5))
  if not i:
   for l,c in zip(classes,cols):
    sub2=sub[sub.celltype_major==l];aa.scatter(sub2.u,sub2.v,s=7 if j else 1.2,color=c,lw=0)
  else:
   sub=sub.sort_values(n)
   aa.scatter(sub.u,sub.v,s=np.where(sub[n]>0,9 if j else 2.8,6 if j else 1),c=[mix(P,.14+.86*f/6) if f>0 else '#DCE2E8' for f in sub[n]],lw=0)
line(2,175,178,175)

panel('f',2,145,'Expression by cell type')
for j,n in enumerate(cases):t(32+12*j,149,n,6,P,b=True)
mx=m[m.celltype_major!='Normal Epithelial'].groupby('celltype_major')[cases].mean().max().max()
for i,l in enumerate(classes[:6]):
 y=153+4*i;t(2,y,l,5.9,K,'left')
 for j,n in enumerate(cases):
  r=m.loc[m.celltype_major==l,n];x=32+12*j
  if r.max()>0:dot(x,y,1.96*np.sqrt((r>0).mean()),mix(P,.14+.86*r.mean()/mx),P)
  else:t(x,y,'–',6,G)
for j,q in enumerate([.1,.5,.9]):
 dot(28+12*j,178,1.96*np.sqrt(q),mix(P,.55));t(31+12*j,178,'%d%%'%(q*100),5.7,G,'left')
t(2,178,'Detected',5.7,G,'left');t(2,182.5,'Mean expression',5.7,G,'left');grad(30,182.5,P,0,'%.2f'%mx)
panel('g',66,145,'Cell-type localization in held-out patients')
t(163,145,'Patients, mean and 95% CI',6,G)
fx=lambda x:119+28*x
for j in [-.5,0,.5,1,1.5]:
 x=fx(j);line(x,149,x,178,G if j==0 else L);t(x,180,j,5.7,G)
for j,(l,c) in enumerate(zip(['fibroblast','endothelial','immune'],[T,B,P])):
 for i,n in enumerate(['BRCA','HNSC','LUAD']):
  y=150.5+10*j+3*i;r=h[(h.cancer==n)&(h.cell_class==l)];u=r.iloc[0]
  assert np.isclose(r.score.mean(),u.mean_difference) and len(r)==u.n_patients
  if i==1:t(66,y,l.title(),5.9,c,'left',1)
  t(82,y,n+' (n=%d)'%len(r),5.7,K,'left')
  line(fx(u.ci_low),y,fx(u.ci_high),y,c,.85)
  for f,dy in zip(r.score,np.linspace(-.92,.92,len(r))):dot(fx(f),y+dy,.49,c)
  ax.scatter(fx(u.mean_difference),y,s=8,color=K,marker='D',zorder=5)
  t(173,y,'%.3f'%u.mean_difference,5.9,K,b=True)
t(132,183.3,'Difference from matched background (log2)',6,G)

name=str(o/'Fig5')
for ext in ['.pdf','.svg','.png']:fig.savefig(name+ext,dpi=300)
fig.savefig(name+'.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
audit_figure(fig,spec=spec,pdf_path=name+'.pdf')
im=Image.open(name+'.png');im.thumbnail((900,940));im.save(o/'preview.png')


