from pathlib import Path
import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
import matplotlib as m
m.use('Agg')
import matplotlib.pyplot as plt,numpy as np,pandas as pd,shutil,sys
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
out=Path(__file__).resolve().parents[1]
for s in ['figures','checks','source','docs','logs','configs','reports','results']:(out/s).mkdir(exist_ok=True)
m.rcParams.update({'font.family':'Arial','font.size':8,'axes.titlesize':9,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#97aab6','axes.linewidth':.6,'axes.labelcolor':'#22394b','text.color':'#193448','xtick.color':'#44576a','ytick.color':'#44576a','ytick.major.size':0,'xtick.major.size':2,'legend.frameon':False,'legend.fontsize':7.5,'pdf.fonttype':42,'svg.fonttype':'none'})
C=['#007E80','#CC6433','#7162A4'];G='#718598';D='#17364E';L='#e5ebef'
N=['CPDB','STRINGdb'];T=['BRCA','HNSC','LUAD'];S=[42,2026,3407];K=['fibroblast','endothelial','immune']
def file(n):return out/'source'/n
def read(n):return pd.read_csv(file(n+('.csv' if not n.endswith('gz') else '')))
def sub(x,**kw):
 for k,v in kw.items():x=x[x[k]==v]
 return x
def get(x,**kw):
 z=sub(x,**kw);assert len(z)==1,(kw,z.shape);return z.iloc[0]
def fig(num,title,subtitle,h=5.8):
 global f,name
 name='Fig'+str(num);f=plt.figure(figsize=(7.2,h))
 f.text(.03,1-.21/h,'FIG. '+str(num),weight='bold',color=C[0],size=9)
 f.text(.155,1-.21/h,title,weight='bold',size=12)
 f.text(.03,1-.41/h,subtitle,color='#4f6777')
def ax(pos,title,grid='x'):
 a=f.add_axes(pos);a.set_title(title,loc='left',pad=9);a.set_axisbelow(True)
 if grid:a.grid(axis=grid,color=L,lw=.6)
 return a
def zero(a):a.axvline(0,color=G,lw=.8,ls='--')
def ci(a,r,y,color,v='mean_difference',lo='ci_low',hi='ci_high',mk='o'):
 a.plot([r[lo],r[hi]],[y,y],color=color,lw=1.35);a.plot(r[v],y,mk,color=color,ms=4.7,mec='white',mew=.5)
pdf=PdfPages(out/'reports/ACT_CTP_figures.pdf')
def save(note):
 f.text(.03,.023,note,size=7,color='#516779')
 f.canvas.draw()
 for t in f.findobj(m.text.Text):
  if t.get_visible() and t.get_text():
   b=t.get_window_extent()
   if not t.get_clip_on() and (b.x0< -1 or b.x1>f.bbox.x1+1 or b.y0< -1 or b.y1>f.bbox.y1+1):print('bounds',name,t.get_text())
 pdf.savefig(f,dpi=350)
 for ext in ['pdf','svg','png','tiff']:
  if ext=='tiff' and 'draft' in sys.argv:continue
  f.savefig(out/('figures/'+name+'.'+ext),dpi=600 if ext=='tiff' else 320,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}))
 f.savefig(out/('checks/'+name+'.png'),dpi=95);plt.close(f)
fig('S5','Patient coverage and sensitivity analyses','Coverage of the frozen union analysis (a)   /   Full versus no text, seed 42, H3C-filtered lists (b–d)',5.8)
a=ax([.15,.61,.37,.225],'a   Paired patients',None)
q=read('stage3_single_cell_summary')
M=np.array([[get(q,cancer=t,cell_class=k)['n_patients_'+s] for t in T for s in ['discovery','validation']] for k in K])
a.imshow(M,cmap='GnBu',aspect='auto',vmin=0,vmax=19)
for (i,j),val in np.ndenumerate(M):a.text(j,i,str(val),ha='center',va='center',color=D if val<12 else 'white')
a.set_xticks(range(6),['D','H']*3);a.set_yticks(range(3),['Fibroblast','Endothelial','Immune'])
for j,t in enumerate(T):a.text((j+.5)/3,-.29,t,transform=a.transAxes,ha='center')
b=ax([.67,.61,.30,.225],'b   Leave one patient out');zero(b)
q=read('3C_leave_one_out')
for j,t in enumerate(T):
 for i,n in enumerate(N):
  r=get(q,cancer=t,network=n,cell_class='fibroblast');y=2-j+.1-.2*i;b.plot([r.loo_min,r.loo_max],[y,y],lw=2,color=C[i]);b.scatter(r.full_mean,y,color=C[i],s=12)
b.set_yticks(range(3),T[::-1]);b.set_xlabel('F−B preference')
q=read('3C_min_cells_pseudocount')
for i,n in enumerate(N):
 a=ax([.1+i*.49,.14,.38,.275],['c   CPDB','d   STRINGdb'][i],'y')
 for j,t in enumerate(T):
  r=sub(q,network=n,cancer=t).sort_values(['min_cells','pseudocount'])
  for k in range(3):a.plot(range(k*3,k*3+3),r.mean_difference.iloc[k*3:k*3+3],'o-',ms=3,lw=1,color=C[j],label=t if not k else None)
 a.set_xticks(range(9),['0.5','1','2']*3);a.set_xlabel('Minimum cells',labelpad=17)
 for pos,tick in zip([1,4,7],['10','20','30']):a.text(pos,-.19,tick,transform=a.get_xaxis_transform(),ha='center',weight='bold')
 for v in [2.5,5.5]:a.axvline(v,ls=':',color=G)
 if not i:a.set_ylabel('F−B preference')
 else:a.legend(loc='lower center',bbox_to_anchor=(.45,1.13),ncol=3)
save('a  D, discovery; H, holdout.   b  CPDB (teal), STRINGdb (orange); lines show omission ranges.   c–d  Tick labels are pseudocounts.')
fig('S6','Rank cutoffs and network coverage','Fibroblast preference   /   Full minus no text   /   Seed 42 only   •   Global gene identifiers',6.5)
q=sub(read('4A_contrasts'),cell_class='fibroblast',contrast='F_minus_B')
w=sub(read('4B_pool_contrasts'),cell_class='fibroblast',contrast='F_minus_B')
for j,t in enumerate(T):f.text(.69+.10*j,.933,t,color=C[j],weight='bold')
for i,n in enumerate(N):
 for l,kind in enumerate(['cumulative','interval','pool']):
  a=ax([.098+i*.48,[.665,.382,.108][l],.385,.175],chr(97+i+2*l)+'   '+n+'  /  '+['Cumulative','Rank interval','Eligible pool'][l],'y')
  a.axhline(0,ls='--',lw=.7,color=G)
  for j,t in enumerate(T):
   if l<2:r=sub(q,network=n,cancer=t,kind=kind).sort_values('k' if not l else 'start')
   else:r=sub(w,network=n,cancer=t).sort_values('pool',ascending=False)
   xx=np.arange(len(r))+.1*(j-1);yy=r.mean_difference
   a.errorbar(xx,yy,yerr=[yy-r.ci_low,r.ci_high-yy],fmt='o-' if not l else 'o',ms=3,color=C[j],lw=.95,elinewidth=.7)
  a.set_xticks(range(len(r)),[['20','50','100','200','500','1k','2k'],['1–50','51–100','101–200','201–500','501–1k','1k–2k'],['Original','Shared']][l],fontsize=7)
  if l==2:a.set_xlim(-.5,1.5)
  if not i:a.set_ylabel('F−B preference')
  if i:
   m2=f.axes[l];low=min(m2.get_ylim()[0],a.get_ylim()[0]);hi=max(m2.get_ylim()[1],a.get_ylim()[1]);m2.set_ylim(low,hi);a.set_ylim(low,hi)
save('Patient 95% intervals. Top 100 was prespecified. Other cutoffs are descriptive. Shared pool, 8,285 genes. 1k = 1,000.')
fig('S7','Rank migration and regression sensitivity','Global eligible pools   /   Seed 42   •   Points below the diagonal gained rank after adding text',6.2)
v=read('4D_main_models');u=read('4D_loco');q=read('4D_per_cancer');perm=read('4D_permutation')
from matplotlib.colors import LogNorm
for i,n in enumerate(N):
 a=ax([.105+i*.485,.582,.365,.264],['a   CPDB','b   STRINGdb'][i],None)
 def ranks(g):return read('ranking_'+n+'_'+g+'_global.csv.gz').set_index('gene')['rank']
 z=pd.concat([ranks('B'),ranks('F')],axis=1).dropna();assert len(z)==[10056,9490][i]
 hm=a.hist2d(z.iloc[:,0],z.iloc[:,1],bins=60,cmap='GnBu',norm=LogNorm(1,80),cmin=1)
 if i==1:
  from matplotlib.ticker import NullLocator
  cb=f.colorbar(hm[3],cax=f.add_axes([.963,.582,.009,.264]),ticks=[1,10,80]);cb.ax.set_yticklabels(['1','10','80'],fontsize=6);cb.ax.yaxis.set_minor_locator(NullLocator())
 a.plot([0,10100],[0,10100],ls='--',color=C[1],lw=1);a.set_xlabel('Rank without text');a.set_ylabel('Full-model rank');a.set_xlim(0,10100);a.set_ylim(0,10100)
 a=ax([.176+i*.437,.127,.35,.306],['c   CPDB','d   STRINGdb'][i]);zero(a)
 rows=[get(v,network=n,model='spline_B_pct',outcome='rank_change_pct')]+[get(q,network=n,cancer=t,outcome='rank_change_pct') for t in T]+[get(u,network=n,held_out=t,outcome='rank_change_pct') for t in T]
 for j,r in enumerate(rows):ci(a,r,6-j,([D]+C+C)[j],'coef')
 a.set_yticks(range(6,-1,-1),['All cancers']+T+['Omit '+t for t in T] if i==0 else []);a.set_xlabel('Rank gain (percentile points)');a.set_ylim(-.6,6.6)
 a.text(.99,1.07,'Permutation P = %.3f'%get(perm,network=n).perm_p_two_sided,transform=a.transAxes,ha='right',fontsize=7)
 if i:
  b=f.axes[1];lo=min(b.get_xlim()[0],a.get_xlim()[0]);hi=max(b.get_xlim()[1],a.get_xlim()[1]);a.set_xlim(lo,hi);b.set_xlim(lo,hi)
save('a–b  Darker bins contain more genes (log scale).   c–d  Adjusted coefficients per log$_2$ unit of fibroblast preference and HC3 95% intervals.')

pdf.close()
