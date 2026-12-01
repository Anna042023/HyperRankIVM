from pathlib import Path
import numpy as np,pandas as pd,json
from sklearn.linear_model import LinearRegression
P=Path(__file__).resolve().parent
c=pd.read_csv(P/'cases.csv'); t=pd.read_csv(P/'timings.csv'); cal=t[t.split=='calibration'];test=t[t.split=='test'];ct=c[c.split=='test'];assert t.correct.all();assert len(cal)==48*10 and len(test)==80*25;assert test.groupby(['case','policy']).size().eq(5).all()
med=test.groupby(['case','policy']).total_ms.median().unstack().reset_index().merge(ct,on='case'); med['oracle_plan']=np.where(med["sparse"]<med["rebuild"],'sparse','rebuild')
selected=test.groupby(['case','policy']).chosen_plan.agg(lambda x:x.mode()[0]).unstack().reset_index();med=med.merge(selected[['case','fixed50','adaptive','safe']].rename(columns={k:k+'_plan' for k in ['fixed50','adaptive','safe']}),on='case');med.to_csv(P/'condition_medians.csv',index=False)
rows=[]
for name,mask in [('all',np.ones(len(med),bool)),('uniform',med.layout=='uniform'),('clustered',med.layout=='clustered'),('720 groups',med.groups==720),('1800 groups',med.groups==1800),('64 variables',med.n==64),('256 variables',med.n==256)]+[(str(int(k*100))+'% churn',med.churn==k) for k in sorted(med.churn.unique())]:
 a=med[mask]
 for p in ['fixed50','adaptive','safe']:
  rows.append(dict(slice=name,policy=p,cases=len(a),accuracy=(a[p+'_plan']==a.oracle_plan).mean(),speedup_gmean=np.exp(np.log(a.fixed50/a[p]).mean()),faster_conditions=int((a[p]<a.fixed50).sum()),slower_conditions=int((a[p]>a.fixed50).sum()),plan_switches=int((a[p+'_plan']!=a.fixed50_plan).sum()),median_ms=a[p].median()))
s=pd.DataFrame(rows);s.to_csv(P/'policy_summary.csv',index=False)
# Actual measured online times, including features and inference. Pair by repetition within each condition.
pair=test.pivot(index=['case','rep'],columns='policy',values='total_ms').reset_index();pair['adaptive_faster']=pair.adaptive<pair.fixed50;pair['safe_faster']=pair.safe<pair.fixed50;pair.to_csv(P/'paired_online.csv',index=False)
oh=test.groupby('policy')[['feature_ms','inference_ms','decision_ms','materialize_ms','total_ms']].agg(['median',lambda x:x.quantile(.95)]);oh.columns=['_'.join([x,'median' if y=='median' else 'p95']) for x,y in oh.columns];oh.to_csv(P/'overhead_summary.csv')
# Fit a descriptive independent materialization timing model on calibration only.
mat=t.groupby(['case','policy']).materialize_ms.median().reset_index().merge(c[['case','split','output_elements','n','w','d']],on='case');mat=mat[mat.policy.isin(['sparse','rebuild'])];train=mat.split=='calibration';X=mat[['output_elements']].values; model=LinearRegression(positive=True).fit(X[train],mat.materialize_ms[train]);mat['pred_ms']=model.predict(X);mat.to_csv(P/'materialization_fit.csv',index=False)
mt=mat[~train];stats=dict(calibration_conditions=int(c.split.eq('calibration').sum()),test_conditions=int(c.split.eq('test').sum()),executions=len(t),test_executions=len(test),correct=int(t.correct.sum()),max_error=float(t.max_error.max()),materialization_intercept_ms=float(model.intercept_),materialization_coefficient_ms_per_element=float(model.coef_[0]),materialization_test_mae_ms=float(np.abs(mt.pred_ms-mt.materialize_ms).mean()),materialization_test_median_abs_pct=float(np.median(np.abs(mt.pred_ms-mt.materialize_ms)/mt.materialize_ms)),paired_adaptive_faster=int(pair.adaptive_faster.sum()),paired_safe_faster=int(pair.safe_faster.sum()),paired_repetitions=len(pair),adaptive_unanimous=int(pair.groupby('case').adaptive_faster.agg(['sum','count']).eval('sum==0 or sum==count',engine='python').sum()),safe_unanimous=int(pair.groupby('case').safe_faster.agg(['sum','count']).eval('sum==0 or sum==count',engine='python').sum()))
(P/'summary.json').write_text(json.dumps(stats,indent=2)); print(s[s.slice=='all'].to_string(index=False));print(oh.to_string());print(stats)
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False});fig,ax=plt.subplots(1,2,figsize=(7.0,2.7))
for policy,label,marker in [('fixed50','Fixed 50%','o'),('adaptive','Online model','s'),('safe','Margin rule','^')]:
 a=med.groupby('churn');ratio=a.apply(lambda q:np.exp(np.log(q.fixed50/q[policy]).mean()),include_groups=False);ax[0].plot(ratio.index*100,ratio.values,marker=marker,label=label)
ax[0].axhline(1,color='.6',linestyle=':',linewidth=.8);ax[0].set_xlabel('Changed groups (%)');ax[0].set_ylabel('Fixed/policy latency');ax[0].legend(frameon=False,fontsize=8)
for policy,label in [('adaptive','Online model'),('safe','Margin rule')]:
 a=test[test.policy==policy];ax[1].boxplot([a.feature_ms,a.inference_ms],positions=[1,2] if policy=='adaptive' else [4,5],widths=.6,showfliers=False)
ax[1].set_xticks([1,2,4,5],['Feature','Infer','Feature','Infer'],rotation=20);ax[1].set_ylabel('Decision component (ms)');ax[1].text(1.5,1.03,'Online model',ha='center',transform=ax[1].get_xaxis_transform(),fontsize=8);ax[1].text(4.5,1.03,'Margin rule',ha='center',transform=ax[1].get_xaxis_transform(),fontsize=8);fig.tight_layout();fig.savefig(P/'online_policy.pdf');fig.savefig(P/'online_policy.png',dpi=200)
