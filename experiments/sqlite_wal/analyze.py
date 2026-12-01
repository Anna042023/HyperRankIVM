from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent; d=pd.read_csv(P/'streams.csv');d['total_with_checkpoint_ms']=d.request_ms+d.checkpoint_ms
modes=['full_dense','half_dense','half_direct']; names=['Full/dense','Half/dense','Half/direct']; base=d[d['mode']==modes[0]].set_index(['seed','rep']);rows=[]
for mode in modes:
 z=d[d['mode']==mode].set_index(['seed','rep']).loc[base.index]; ratio=base.total_with_checkpoint_ms/z.total_with_checkpoint_ms
 rows.append(dict(mode=mode,geomean_speedup=np.exp(np.log(ratio).mean()),faster_streams=int((ratio>1).sum()),mean_table_bytes=z.table_bytes.mean(),mean_index_bytes=z.reverse_index_bytes.mean(),mean_db_bytes=z.db_bytes.mean(),mean_wal_bytes=z.wal_bytes.mean()))
pd.DataFrame(rows).to_csv(P/'summary.csv',index=False)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(1,2,figsize=(6.8,2.3),layout='constrained');x=np.arange(3)
for k,mode in enumerate(modes):
 z=d[d['mode']==mode].set_index(['seed','rep']).loc[base.index]; ratio=base.total_with_checkpoint_ms/z.total_with_checkpoint_ms
 ax[0].scatter(np.full(len(ratio),k)+np.linspace(-.12,.12,len(ratio)),ratio,s=15,alpha=.75,color='#276c8e');ax[0].scatter(k,np.exp(np.log(ratio).mean()),marker='D',s=40,color='#b45c26',zorder=3)
ax[0].axhline(1,c='black',lw=.7,ls='--');ax[0].set_xticks(x,names,rotation=15);ax[0].set_ylabel('Speedup (×)');ax[0].set_title('(a) Complete stream')
s=pd.DataFrame(rows);ax[1].bar(x-.18,s.mean_table_bytes/1024,.36,label='Support table',color='#276c8e');ax[1].bar(x-.18,s.mean_index_bytes/1024,.36,bottom=s.mean_table_bytes/1024,label='Reverse index',color='#d7975b');ax[1].bar(x+.18,s.mean_db_bytes/1024,.36,label='DB file',color='#a7a9ac');ax[1].set_xticks(x,names,rotation=15);ax[1].set_ylabel('Size (KiB)');ax[1].set_title('(b) Final database footprint');ax[1].set_ylim(0,78);ax[1].legend(frameon=False,fontsize=8,loc='upper left');fig.savefig(P/'durable_comparison.pdf');plt.close(fig)
