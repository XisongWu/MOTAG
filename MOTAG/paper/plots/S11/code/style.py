from pathlib import Path
import pandas as pd,numpy as np,matplotlib as mpl,logging
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch,Polygon,Circle,FancyArrowPatch
from PIL import Image
logging.getLogger('fontTools').setLevel(logging.ERROR)
mpl.rcParams.update({'font.family':'Arial','font.size':7.5,'svg.fonttype':'none','pdf.fonttype':42,'svg.hashsalt':'actctp','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.5,'ytick.major.size':0,'xtick.major.size':2})
o=Path(__file__).resolve().parents[1];d=o/'data';out=o/'figures'
def read(n):return pd.read_csv(d/(n+'.csv'))
P='#683D90';T='#218884';B='#3777A6';R='#CB574A';Y='#E6AD36';K='#203349';G='#53697B';L='#DDE6ED';F='#F3F6F9';W='#FFFFFF';V='#F2EDF8';M='#E5F4F1'
class Page:
 def __init__(s,num,height):
  s.n='Fig'+str(num);s.h=height;s.f=plt.figure(figsize=(7.08661417,height/25.4));s.pan('start')
 def pan(s,name):
  s.a=s.f.add_axes([0,0,1,1],frameon=False);s.a.set(xlim=(0,180),ylim=(s.h,0));s.a.axis('off');s.a.set_gid(s.n+'_'+name)
 def t(s,x,y,v,size=7.4,c=K,b=False,a='left',**kw):
  return s.a.text(x,y,str(v),fontsize=size,color=c,weight='bold' if b else 'normal',va='center',ha=a,**kw)
 def title(s,x,y,k,v):
  s.pan(k);s.t(x,y,k,11,P,True);s.t(x+6,y,v,9,K,True)
 def box(s,x,y,w,h,c=F,r=0,e='none',lw=.55):
  s.a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size='+str(r),fc=c,ec=e,lw=lw) if r else Rectangle((x,y),w,h,fc=c,ec=e,lw=lw))
 def line(s,x,y,u,v,c=L,lw=.65,ls='-'):s.a.plot([x,u],[y,v],color=c,lw=lw,ls=ls,zorder=1)
 def dot(s,x,y,r=1,c=T,e='none'):s.a.add_patch(Circle((x,y),r,fc=c,ec=e,lw=.65,zorder=2))
 def arrow(s,x,y,u,v,c=G):s.a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=8,lw=.8,color=c,shrinkA=0,shrinkB=0))
 def key(s,x,y,l,c):
  s.dot(x,y,1.13,c);s.t(x+2.5,y,l,7.1)
 def save(s):
  f=s.f;n=out/s.n
  f.savefig(str(n)+'.svg');f.savefig(str(n)+'.pdf',dpi=300)
  f.savefig(str(n)+'.png',dpi=300)
  f.savefig(str(n)+'.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
  im=Image.open(str(n)+'.png');im.thumbnail((890,1120));im.save(o/'checks'/(s.n+'.png'));plt.close(f)
def mix(c,x,base=F):return mpl.colors.to_hex(np.array(mpl.colors.to_rgb(base))*(1-x)+np.array(mpl.colors.to_rgb(c))*x)
