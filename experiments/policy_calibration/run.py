"""Independent synthetic SQLite benchmark, timing each online policy's actual chosen execution."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
import sys,time,json,itertools,platform,sqlite3
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'rank_maintenance'));import run as base
REPS=5; MARGIN=.10; ABS_MS=.05
FEATURES=['delta_keys','affected_rows','old_nnz','old_affected_degree','old_width','churn','n','w','d','output_elements','refresh_proxy']
SHAPES=list(itertools.product([64,256],[8,32],[8,16]))
def prepare(seed,layout,g,n,w,d,churn):
    base.N=n; base.W=w; base.D=d
    rng=np.random.default_rng(seed*100000+g+n*17+(layout=='clustered'))
    def gs(k):
        out=[]
        for _ in range(k):
            b=int(rng.integers(8));pool=np.arange(n) if layout=='uniform' else np.arange(b*(n//8),(b+1)*(n//8));out.append(tuple(sorted(rng.choice(pool,int(rng.integers(2,5)),replace=False).tolist())))
        return out
    old=gs(g);c0,ctr=base.counts(old);r0=base.rank_rows(c0,np.arange(n));a0=base.close(r0);v=rng.normal(size=(n,w*d));s0,deg0,last0=base.factors(a0,v)
    m=max(1,round(g*churn));ix=rng.choice(g,m,replace=False);new=list(old)
    for i,grp in zip(ix,gs(m)):new[i]=grp
    c1,_=base.counts(new);delta=[(int(i),int(j),int(c1[i,j]-c0[i,j])) for i,j in zip(*np.nonzero(c1-c0))];r1=base.rank_rows(c1,np.arange(n));a1=base.close(r1);s1,deg1,last1=base.factors(a1,v);z1=base.output(s1,deg1,last1,v)
    cache=(int(np.count_nonzero(c0)),int(deg0.max()))
    return ctr,delta,c0,r0,a0,s0,deg0,last0,v,c1,r1,a1,z1,cache
def feat(delta,deg0,cache,n,w,d,churn):
    rows=np.unique([i for i,j,z in delta]);old_degree=int(deg0[rows].sum());return np.array([len(delta),len(rows),cache[0],old_degree,cache[1],churn,n,w,d,n*w*d,old_degree*w*d],dtype=float)
def choose(x,models):
    return [float(np.exp(np.dot((x-m['mean'])/m['scale'],m['coef'])+m['intercept'])) for m in models]
def casegen(split):
    if split=='calibration':
        for (n,w,d),g,c in itertools.product(SHAPES,[180,720],[.2,.5,.8]):yield 101,'uniform',g,n,w,d,c
    else:
        for (n,w,d),layout,g,c in itertools.product(SHAPES,['uniform','clustered'],[720,1800],[.3,.4,.5,.6,.7]):
            # Balanced fractional factorial: each shape has both layouts and both group counts.
            if ((int(n==256)+int(w==32)+int(d==16))%2)==int((layout=='clustered')==(g==1800)):
                yield 202,layout,g,n,w,d,c
def run_split(split,models=None):
    records=[];cases=[]
    for idx,(seed,layout,g,n,w,d,churn) in enumerate(casegen(split)):
        cid=f'{seed}-{layout}-{g}-{n}-{w}-{d}-{churn:.2f}';ctr,delta,c0,r0,a0,s0,deg0,last0,v,c1,r1,a1,z1,cache=prepare(seed,layout,g,n,w,d,churn)
        x=feat(delta,deg0,cache,n,w,d,churn);cases.append(dict(case=cid,split=split,seed=seed,layout=layout,groups=g,**dict(zip(FEATURES,x)),actual_frontier=int(np.any(a1!=a0,axis=1).sum()),width_changed=int(a1.sum(1).max()!=a0.sum(1).max())))
        policies=['sparse','rebuild'] if split=='calibration' else ['sparse','rebuild','fixed50','adaptive','safe']
        for rep in range(REPS):
            offset=(rep+idx)%len(policies);order=policies[offset:]+policies[:offset]
            for pos,policy in enumerate(order):
                db=base.conn(ctr);t0=time.perf_counter_ns();fixed='sparse' if churn<.5 else 'rebuild';p=policy;feature_ns=0;infer_ns=0;pred_s=pred_r=float('nan')
                if policy=='fixed50':p=fixed
                elif policy in ('adaptive','safe'):
                    y=feat(delta,deg0,cache,n,w,d,churn);t1=time.perf_counter_ns();pred_s,pred_r=choose(y,models);t2=time.perf_counter_ns();feature_ns=t1-t0;infer_ns=t2-t1;p='sparse' if pred_s<pred_r else 'rebuild'
                    if policy=='safe' and p!=fixed:
                        f=pred_s if fixed=='sparse' else pred_r;b=min(pred_s,pred_r)
                        if f-b<max(MARGIN*f,ABS_MS,(t2-t0)/1e6):p=fixed
                t3=time.perf_counter_ns();sql,maint,write,kernel,c,r,a,z=base.run(db,delta,c0,r0,a0,s0,deg0,last0,v,p);t4=time.perf_counter_ns();db.close()
                err=float(np.max(np.abs(z-z1)));correct=bool(np.array_equal(c,c1) and np.array_equal(r,r1) and np.array_equal(a,a1) and err<1e-10);assert correct,(cid,p,err)
                records.append(dict(case=cid,split=split,rep=rep,order=pos,policy=policy,chosen_plan=p,sql_ms=sql,maintenance_ms=maint,materialize_ms=write,kernel_ms=kernel,feature_ms=feature_ns/1e6,inference_ms=infer_ns/1e6,decision_ms=(t3-t0)/1e6,total_ms=(t4-t0)/1e6,pred_sparse_ms=pred_s,pred_rebuild_ms=pred_r,correct=correct,max_error=err))
        if split=='test':
            pd.DataFrame(cases[-1:]).to_csv(P/'test_cases_partial.csv',mode='a',header=not (P/'test_cases_partial.csv').exists(),index=False)
            pd.DataFrame(records[-REPS*len(policies):]).to_csv(P/'test_timings_partial.csv',mode='a',header=not (P/'test_timings_partial.csv').exists(),index=False)
        if idx%10==0:print(split,idx,flush=True)
    return pd.DataFrame(cases),pd.DataFrame(records)
def main():
    c,t=run_split('calibration');c.to_csv(P/'calibration_cases.csv',index=False);t.to_csv(P/'calibration_timings.csv',index=False)
    med=t.groupby(['case','policy']).total_ms.median().unstack().reset_index().merge(c,on='case');models=[]
    for plan in ['sparse','rebuild']:
        m=make_pipeline(StandardScaler(),Ridge(alpha=10.0));m.fit(med[FEATURES],np.log(med[plan]));models.append(dict(plan=plan,mean=m[0].mean_,scale=m[0].scale_,coef=m[-1].coef_,intercept=float(m[-1].intercept_)))
    (P/'model.json').write_text(json.dumps(dict(features=FEATURES,alpha=10,safety_relative=MARGIN,safety_absolute_ms=ABS_MS,models=models),default=lambda x:x.tolist(),indent=2))
    for name in ['test_cases_partial.csv','test_timings_partial.csv']:
        (P/name).unlink(missing_ok=True)
    c2,t2=run_split('test',models);pd.concat([c,c2]).to_csv(P/'cases.csv',index=False);pd.concat([t,t2]).to_csv(P/'timings.csv',index=False)
    (P/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),sqlite=sqlite3.sqlite_version,numpy=np.__version__,platform=platform.platform(),repetitions=REPS,shapes=SHAPES),indent=2));print('complete',len(t)+len(t2),flush=True)
if __name__=='__main__':
    if '--resume-calibrated' in sys.argv:
        c=pd.read_csv(P/'calibration_cases.csv');t=pd.read_csv(P/'calibration_timings.csv')
        models=json.loads((P/'model.json').read_text())['models']
        for m in models:
            for k in ['mean','scale','coef']:m[k]=np.array(m[k])
        for name in ['test_cases_partial.csv','test_timings_partial.csv']:(P/name).unlink(missing_ok=True)
        c2,t2=run_split('test',models);pd.concat([c,c2]).to_csv(P/'cases.csv',index=False);pd.concat([t,t2]).to_csv(P/'timings.csv',index=False)
        (P/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),sqlite=sqlite3.sqlite_version,numpy=np.__version__,platform=platform.platform(),repetitions=REPS,shapes=SHAPES),indent=2));print('complete',len(t)+len(t2),flush=True)
    else:main()
