from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;d=pd.read_csv(P/'timings.csv');k=['n','layout','step','churn'];m=d.groupby(k+['policy']).total_ms.median().unstack();s=d.groupby(['n','layout','rep','policy']).total_ms.sum().unstack();f=d[d.policy=='sparse'].groupby(k)[['affected_rows','actual_frontier','width_changed','changed_groups']].first().reset_index();f['affected_fraction']=f.affected_rows/f.n;f['frontier_fraction']=f.actual_frontier/f.n;f=f.merge(m.reset_index(),on=k);f['sparse_faster']=f['sparse']<f.rebuild;f.to_csv(P/'positions.csv',index=False);p=f.pivot(index=['n','step','churn'],columns='layout',values=['affected_fraction','frontier_fraction','sparse_faster','changed_groups']);p.columns=['_'.join(x) for x in p.columns];p['different_winner']=p.sparse_faster_concentrated!=p.sparse_faster_dispersed;p.to_csv(P/'matched_positions.csv');s.to_csv(P/'stream_totals.csv');res=[]
for policy in m.columns:
 choice=d[d.policy==policy].groupby(k).chosen_plan.first();res.append(dict(policy=policy,agreement=np.mean((choice=='sparse')==(m['sparse']<m.rebuild)),position_geo=np.exp(np.log(m.fixed50/m[policy]).mean()),stream_geo=np.exp(np.log(s.fixed50/s[policy]).mean()),decision_median_ms=d[d.policy==policy].decision_ms.median(),delta_median_ms=d[d.policy==policy].delta_ms.median(),faster_streams=int((s[policy]<s.fixed50).sum())))
pd.DataFrame(res).to_csv(P/'summary.csv',index=False)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42});fig,ax=plt.subplots(1,2,figsize=(7,2.75),layout='constrained')
for kind,style in [('concentrated','o-'),('dispersed','s--')]:
 a=f[f.layout==kind].groupby('churn').frontier_fraction.median();ax[0].plot(a.index*100,a.values*100,style,label=kind.capitalize())
ax[0].set(xlabel='Changed groups (%)',ylabel='Changed neighborhood rows (%)',title='(a) Structural propagation');ax[0].legend(frameon=False,fontsize=8)
for kind,style in [('concentrated','o-'),('dispersed','s--')]:
 a=f[f.layout==kind].groupby('churn').sparse_faster.mean();ax[1].plot(a.index*100,a.values*100,style,label=kind.capitalize())
ax[1].set(xlabel='Changed groups (%)',ylabel='Sparse faster (%)',title='(b) Faster physical plan',ylim=(-4,104));ax[1].legend(frameon=False,fontsize=8)
fig.savefig(P/'frontier.pdf');fig.savefig(P/'frontier.png',dpi=180);plt.close(fig)
print(pd.DataFrame(res).to_string(index=False))
