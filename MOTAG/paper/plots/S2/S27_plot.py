from pathlib import Path
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
out=Path(__file__).parent
mpl.rcParams.update({'font.family':'Arial','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','text.color':'#242338','xtick.color':'#46475a'})
x=pd.read_csv(out/'S27_data.csv')
z=x.groupby(['d','k']).mean(numeric_only=True)
a=z.AUPRC.unstack()
b=100*(z.xs(8,level=1)-z.xs(2,level=1))
for t in [a,b]: t.loc['Mean']=t.mean()
names=['CPDB','IRefIndex','IRefIndex_2015','Multinet','PCNet','STRINGdb','Mean']
fig=plt.figure(figsize=(7.15,3.05))
L=fig.add_axes([.165,.19,.30,.655])
R=fig.add_axes([.55,.19,.42,.655])
purple='#7033a6';teal='#16898f'
for ax in [L,R]:
 ax.set_ylim(6.55,-.55);ax.set_yticks([])
 for spine in ax.spines.values():spine.set_visible(False)
 ax.tick_params(length=0)
 ax.axhline(5.52,color='#aeb3c2',lw=.65)
fig.text(.01,.94,'a',weight='bold',size=11)
fig.text(.043,.94,'AUPRC by cancer-type panel',weight='bold',size=9)
fig.text(.502,.94,'b',weight='bold',size=11)
fig.text(.536,.94,'Change from 2 to 8 cancer types',weight='bold',size=9)
L.imshow(a.values,aspect='auto',cmap=LinearSegmentedColormap.from_list('lav',['#f8f6fc','#d4bce9','#672a9d']),vmin=.8,vmax=.874)
L.set_xticks([0,1,2],['2','4','8'])
L.set_xlabel('Cancer types per omics view',labelpad=5)
for i in [.5,1.5]:L.axvline(i,color='white',lw=1.6)
for i in range(6):L.axhline(i+.5,color='white',lw=1.6)
for i,n in enumerate(names):
 w='bold' if i==6 else 'normal'
 L.text(-.62,i,n,ha='right',va='center',weight=w,fontsize=7.6)
 for j,v in enumerate(a.iloc[i]):
  L.text(j,i,'%.4f'%v,ha='center',va='center',weight=w,color='white' if v>.851 else '#242338')
R.set_xlim(-8,14);R.set_xticks([-8,-4,0,4,8,12])
R.grid(axis='x',color='#e5e5ed',lw=.55);R.axvline(0,color='#88899b',lw=.8)
R.set_xlabel('Difference (percentage points)',labelpad=5)
for i,n in enumerate(names):
 R.plot([b.precision.iloc[i],b.recall.iloc[i]],[i,i],color='#bdc1ce',lw=1.1)
for key,col,dy in [('precision',teal,.105),('recall',purple,-.105)]:
 R.scatter(b[key],list(range(7)),s=25,color=col,edgecolors='white',linewidths=.55,zorder=4,label=key.capitalize())
 v=b[key].iloc[-1];sign=1 if v>0 else -1
 R.text(v+sign*.55,6,('%+.2f'%v).replace('-','−'),va='center',ha='left' if sign>0 else 'right',weight='bold',color=col)
R.legend(loc='lower center',bbox_to_anchor=(.5,.98),frameon=False,ncol=2,handletextpad=.1)
for ext in ['png','pdf','svg']:fig.savefig(out/('Fig_S27.'+ext),dpi=300)
fig.savefig(out/'S27_preview.png',dpi=155)
