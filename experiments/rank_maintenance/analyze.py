from pathlib import Path
import numpy as np,pandas as pd,json
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
P=Path(__file__).resolve().parent
x=pd.read_csv(P/'timings.csv');c=pd.read_csv(P/'cases.csv');a=x.groupby(['case','plan']).total_ms.median().unstack().reset_index().merge(c,on='case');a['oracle']=np.minimum(a['sparse'],a.rebuild);a['fixed50']=np.where(a.churn<.5,a['sparse'],a.rebuild)
# Pre-decision predictors only; no measured frontier or post-update width.
features=['delta_keys','affected_rows','old_nnz','old_affected_degree','old_width','churn']
train=a['split']=='calibration';test=~train
m=make_pipeline(StandardScaler(),Ridge(alpha=10.0));m.fit(a.loc[train,features],np.log(a.loc[train,'sparse']/a.loc[train,'rebuild']));a['pred_log_ratio']=m.predict(a[features]);a['pred_plan']=np.where(a.pred_log_ratio<0,'sparse','rebuild');a['adaptive']=np.where(a.pred_plan=='sparse',a['sparse'],a.rebuild);a['oracle_plan']=np.where(a['sparse']<a.rebuild,'sparse','rebuild');a['correct_plan']=a.pred_plan==a.oracle_plan
# Compare using median of each plan's 3 actual measured executions, replayed offline.
res=[]
for label,sel in [('calibration',train),('test',test),('test_uniform',test&(a.layout=='uniform')),('test_clustered',test&(a.layout=='clustered')),('test_1800',test&(a.groups==1800)),('test_seed47',test&(a.seed==47))]:
 d=a[sel];r={'slice':label,'cases':len(d),'model_accuracy':d.correct_plan.mean(),'fixed_accuracy':np.mean(np.where(d.churn<.5,'sparse','rebuild')==d.oracle_plan),'adaptive_vs_fixed_gmean':np.exp(np.log(d.fixed50/d.adaptive).mean()),'adaptive_regret_gmean':np.exp(np.log(d.adaptive/d.oracle).mean()),'fixed_regret_gmean':np.exp(np.log(d.fixed50/d.oracle).mean()),'adaptive_win':int((d.adaptive<d.fixed50).sum()),'adaptive_loss':int((d.adaptive>d.fixed50).sum())};res.append(r)
# per-case repetition spread and paired direction stability
p=x.pivot(index=['case','rep'],columns='plan',values='total_ms').reset_index();p['sparse_win']=p['sparse']<p['rebuild'];q=p.groupby('case').sparse_win.agg(['sum','count']).reset_index();q['unanimous']=(q['sum']==0)|(q['sum']==q['count']);q=q.merge(c[['case','split','layout','groups','churn']],on='case');q.to_csv(P/'pair_stability.csv',index=False)
a.to_csv(P/'policy_replay.csv',index=False);pd.DataFrame(res).to_csv(P/'policy_summary.csv',index=False)
print(pd.DataFrame(res).to_string(index=False));print('stable',q.groupby('split').unanimous.agg(['sum','count']));print('maxerr',x.max_error.max());print('intermediate',c.churn.isin([.3,.4,.5,.6,.7]).sum());print('width',c.width_changed.sum(),c.unchanged_rows_numeric_changed.sum());print('coeff',m[-1].coef_)
(P/'model.json').write_text(json.dumps({'features':features,'alpha':10,'mean':m[0].mean_.tolist(),'scale':m[0].scale_.tolist(),'coefficients':m[-1].coef_.tolist(),'intercept':float(m[-1].intercept_)},indent=2))
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False});fig,ax=plt.subplots(figsize=(6.8,3.1));d=a[test].groupby('churn');
for col,label,style in [('sparse','Always sparse','o-'),('rebuild','Always rebuild','s-'),('fixed50','Fixed 50%','^-'),('adaptive','Cost model (offline)','D-')]:
 ax.plot(d[col].median().index*100,d[col].median(),style,label=label,linewidth=1.3,markersize=4)
ax.set_xlabel('Changed groups (%)');ax.set_ylabel('Median condition latency (ms)');ax.legend(frameon=False,ncol=2);fig.tight_layout();fig.savefig(P/'policy.pdf');fig.savefig(P/'policy.png',dpi=200)
