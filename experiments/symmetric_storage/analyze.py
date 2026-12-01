import pandas as pd,numpy as np,matplotlib.pyplot as plt,json,platform,sqlite3
from pathlib import Path
P=Path(__file__).resolve().parent;c=pd.read_csv(P/'counterfactual.csv');s=pd.read_csv(P/'streams.csv');m=pd.read_csv(P/'case_medians.csv');t=m[m.split=='test'];p=json.loads((P/'selector.json').read_text());k=['seed','step','layout','plan'];r=c[c.split=='test'].groupby(k+['storage'])[['delta_keys','stored_rows','sql_ms','total_ms','maintenance_ms','delta_ms']].median().unstack();z=s.groupby(['seed','layout','rep','storage','policy']).total_ms.sum().unstack(['storage','policy']);z.to_csv(P/'stream_totals.csv');ratios=np.exp(np.log(z[('full','fixed')].values[:,None]/z).mean());summary=[]
for key in z.columns:
 g=s[(s.storage==key[0])&(s.policy==key[1])];summary.append(dict(storage=key[0],policy=key[1],stream_speedup=ratios[key],faster_streams=int((z[key]<z[('full','fixed')]).sum()),decision_median_ms=g.decision_ms.median(),delta_keys=int(g.delta_keys.sum())))
pd.DataFrame(summary).to_csv(P/'policy_summary.csv',index=False)
rows=[]
for field in ['delta_keys','stored_rows','sql_ms','total_ms','maintenance_ms','delta_ms']:
 rows.append(dict(metric=field,geomean_full_over_half=np.exp(np.log(r[field]['full']/r[field]['half']).mean()),pooled_reduction=1-r[field]['half'].sum()/r[field]['full'].sum()))
pd.DataFrame(rows).to_csv(P/'storage_summary.csv',index=False)
a=t.pivot(index=['seed','step','churn'],columns='layout',values=['frontier_fraction','support_fraction','winner','width_changed']);a.columns=['_'.join(x) for x in a.columns];a['different_winner']=a.winner_C!=a.winner_D;a.to_csv(P/'matched_test_positions.csv');
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False});fig,ax=plt.subplots(figsize=(6.9,2.65),layout='constrained')
for layout,label,marker in [('C','Concentrated','o'),('D','Dispersed','s')]:
 sub=t[t.layout==layout].groupby('churn').frontier_fraction.median();ax.plot(sub.index*100,sub.values*100,marker=marker,label=label)
ax.set(xlabel='Changed groups (%)',ylabel='Changed neighborhood rows (%)',xticks=[1,5,10,15,20],ylim=(0,103));ax.legend(frameon=False,loc='upper left');fig.savefig(P/'counterfactual_frontiers.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(6.9,2.7),layout='constrained'); labels=['Full/fixed','Half/fixed','Half/support','Half/joint'];keys=[('full','fixed'),('half','fixed'),('half','support'),('half','joint')];x=np.arange(4)
for idx,key in enumerate(keys):
 v=z[('full','fixed')]/z[key];ax.scatter(np.full(len(v),idx)+np.linspace(-.10,.10,len(v)),v,s=15,alpha=.65);ax.scatter(idx,ratios[key],marker='D',s=52,color='black',zorder=5)
ax.axhline(1,color='black',ls='--',lw=.7);ax.set(xticks=x,xticklabels=labels,ylabel='Complete-stream speedup');fig.savefig(P/'stream_speedup.pdf');fig.savefig(P/'stream_speedup.png',dpi=180);plt.close(fig)
(P/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),sqlite=sqlite3.sqlite_version,numpy=np.__version__,seeds=[101,202,303,404],stream_initial_seeds=[1303,1404],synthetic=True,groups=720,w=8,d=8,counterfactual_reps=3,stream_reps=2,duckdb='not installed'),indent=2))
print(pd.DataFrame(summary).to_string(index=False));print(pd.DataFrame(rows).to_string(index=False))
