from style import *
p=Page('6_rank_detail',80);t=p.t;z=read('ranks');genes=['FN1','ATF2','SHC1','EPHA2','RUNX2']
for j,k in enumerate(['gain','edge_gain']):
 p.title(3+89*j,6,'ab'[j],['No text vs full model','Node text only vs full model'][j])
 a=p.f.add_axes([.104+.493*j,.24,.36,.58]);a.set_gid('rank_values_'+str(j))
 a.set_xscale('symlog',linthresh=10);a.axvline(0,color=G,lw=.6);a.set_axisbelow(True)
 for i,g in enumerate(genes):
  for u,n in enumerate(['CPDB','STRINGdb']):
   y=z[(z.gene==g)&(z.network==n)].sort_values('seed')
   assert len(y)==3
   a.scatter(y[k],i+[-.12,.12][u]+np.array([-.065,0,.065]),s=15,marker=['o','^'][u],c=[T,P][u])
 a.set(yticks=range(5),yticklabels=genes,ylim=(4.45,-.45),xticks=[-50,0,10,100,1000],xticklabels=['−50','0','10','100','1,000'],xlabel='Comparator rank − full rank')
p.key(6,76,'CPDB',T);p.key(29,76,'STRINGdb',P);t(58,76,'Positive values indicate a higher rank with the full model. Each point represents a seed.',7,G)
p.save()
