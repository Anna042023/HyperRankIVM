"""Stateful synthetic SQLite replay. Request coalescing and cache updates are timed."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import sys,time,json,sqlite3,platform,itertools,inspect
from pathlib import Path
from collections import Counter
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'rank_maintenance'));import run as b
ns=time.perf_counter_ns
# Reuse the original physical plans, returning state for the next request.
src=inspect.getsource(b.run).replace('v,plan):','v,plan,rows=None):').replace('rows=np.unique([i for i,j,z in delta]);c=c0.copy()','rows=np.unique([i for i,j,z in delta]) if rows is None else rows;c=c0.copy()').replace(',c,r,a,z\n',',c,r,a,z,s,deg,last\n')
exec(src,b.__dict__); physical=b.run
policies=['sparse','rebuild','fixed50','fused','direct','direct_half'];churns=[.01,.05,.10,.15,.20]*10;reps=2;gate=.10; tau=.25
cal=pd.read_csv(P.parent/'policy_calibration/calibration_cases.csv');ct=pd.read_csv(P.parent/'policy_calibration/calibration_timings.csv');med=ct.groupby(['case','policy']).total_ms.median().unstack().reset_index().merge(cal,on='case')
full=json.loads((P.parent/'policy_calibration/model.json').read_text())['models'];cheap=[];cols=['old_nnz','old_width','churn','n','w','d','output_elements']
for p in ['sparse','rebuild']:
 m=make_pipeline(StandardScaler(),Ridge(alpha=10.)).fit(med[cols],np.log(med[p]));cheap.append(dict(plan=p,mean=m[0].mean_.tolist(),scale=m[0].scale_.tolist(),coef=m[-1].coef_.tolist(),intercept=float(m[-1].intercept_)))
(P/'model.json').write_text(json.dumps(dict(full=full,cheap=cheap,cheap_features=cols,gate_log_gap=gate,training='policy calibration only'),indent=2))
def fold(ms):return [(np.asarray(m['coef'])/np.asarray(m['scale']),m['intercept']-np.dot(np.asarray(m['coef'])/np.asarray(m['scale']),m['mean'])) for m in ms]
F=fold(full);Q=fold(cheap)
def pred(x,models):return np.array([np.dot(x,a)+c for a,c in models])
def generate(seed,layout,n,g,w,d):
 rng=np.random.default_rng(seed*10000+n);bs=n//8
 def grp(block):return tuple(sorted(rng.choice(np.arange(block*bs,(block+1)*bs),3,replace=False).tolist()))
 blocks=np.arange(g)%8;old=[grp(k) for k in blocks];v=rng.normal(size=(n,w*d));cur=list(old);rev=[];truth=[]
 for step,ch in enumerate(churns):
  m=max(1,round(g*ch));rng2=np.random.default_rng(seed*100000+n*101+step);start=step%8
  if layout=='concentrated':ix=np.concatenate([rng2.permutation(np.flatnonzero(blocks==((start+j)%8))) for j in range(8)])[:m]
  else:ix=np.stack([rng2.permutation(np.flatnonzero(blocks==j)) for j in range(8)]).T.ravel()[:m]
  changes=[]
  for i in ix:
   j=grp(blocks[i])
   while j==cur[i]:j=grp(blocks[i])
   changes.append((int(i),j));cur[i]=j
  rev.append(changes);count,_=b.counts(cur);rank=b.rank_rows(count,np.arange(n));adj=b.close(rank);s,deg,last=b.factors(adj,v);truth.append((count,rank,adj,b.output(s,deg,last,v)))
 return old,v,rev,truth
def delta_for(old,changes,collect,half=False):
 counter=Counter()
 for k,new in changes:
  prev=old[k]
  if prev==new:continue
  for grp,sgn in [(prev,-1),(new,1)]:
   for ii,i in enumerate(grp):
    for j in (grp[ii:] if half else grp):counter[i,j]+=sgn
  old[k]=new
 delta=[];rows=set()
 for (i,j),z in counter.items():
  if z:
   delta.append((i,j,z))
   if collect:rows.add(i)
   if half and i!=j:
    delta.append((j,i,z));rows.add(j)
 return delta,np.array(sorted(rows),dtype=int) if collect else None
def main():
 out=P/'timings.csv';out.unlink(missing_ok=True)
 for idx,(seed,layout,n) in enumerate(itertools.product([616],['concentrated','dispersed'],[128,256])):
  g=720;w=d=8;b.N=n;b.W=w;b.D=d
  old,v,rev,truth=generate(seed,layout,n,g,w,d);c0,ctr=b.counts(old);r0=b.rank_rows(c0,np.arange(n));a0=b.close(r0);s0,deg0,last0=b.factors(a0,v);start=(c0,r0,a0,s0,deg0,last0);cache0=(int(np.count_nonzero(c0)),int(deg0.max()));records=[]
  for rep in range(reps):
   off=(idx+rep)%len(policies);order=policies[off:]+policies[:off]
   for pos,policy in enumerate(order):
    cur=list(old);st=start;cache=cache0;db=b.conn(ctr)
    for k,(ch,changes,expected) in enumerate(zip(churns,rev,truth)):
     c,r,a,s,deg,last=st;t0=ns();collect=True;delta,rows=delta_for(cur,changes,collect,policy=='direct_half');t1=ns();fixed='sparse' if ch<.5 else 'rebuild';p=policy;detail=False;fn=0;infer=0;cheap_ns=0
     if policy=='fixed50':p=fixed
     elif policy in ['direct','direct_half']:p='sparse' if len(rows)/n<=tau else 'rebuild'
     elif policy in ['scan','fused','cascade']:
      if policy=='cascade':
       q0=ns();qx=np.array([cache[0],cache[1],ch,n,w,d,n*w*d]);y=pred(qx,Q);q1=ns();cheap_ns=q1-q0
       if abs(y[0]-y[1])>=gate:p='sparse' if y[0]<y[1] else 'rebuild'
       else:detail=True
      else:detail=True
      if detail:
       q0=ns();rr=np.unique([i for i,j,z in delta]).astype(int) if policy=='scan' else rows;dd=int(deg[rr].sum());x=np.array([len(delta),len(rr),cache[0],dd,cache[1],ch,n,w,d,n*w*d,dd*w*d]);q1=ns();y=pred(x,F);q2=ns();fn=q1-q0;infer=q2-q1;p='sparse' if y[0]<y[1] else 'rebuild'
     t2=ns();sql,maint,write,kernel,c1,r1,a1,z,s1,d1,l1=physical(db,delta,*st,v,p,rows);t3=ns()
     if policy in ['scan','fused','cascade']:
      nnz=(cache[0]+int(np.count_nonzero(c1[rows]))-int(np.count_nonzero(c[rows]))) if collect and p=='sparse' else int(np.count_nonzero(c1));cache=(nnz,int(d1.max()))
     t4=ns();st=(c1,r1,a1,s1,d1,l1);err=float(np.max(np.abs(z-expected[3])));ok=all(np.array_equal(x,y) for x,y in zip(st[:3],expected[:3])) and err<1e-10
     if policy in ['scan','fused','cascade']:ok=ok and cache==(int(np.count_nonzero(c1)),int(d1.max()))
     assert ok,(idx,rep,policy,k,err)
     records.append(dict(stream=idx,seed=seed,layout=layout,n=n,w=w,d=d,groups=g,rep=rep,order=pos,step=k,churn=ch,policy=policy,chosen_plan=p,detail=detail,delta_keys=len(delta),affected_rows=len(rows),actual_frontier=int(np.any(a1!=a,axis=1).sum()),changed_groups=len(changes),width_changed=int(d1.max()!=deg.max()),delta_ms=(t1-t0)/1e6,feature_ms=fn/1e6,cheap_ms=cheap_ns/1e6,inference_ms=infer/1e6,decision_ms=(t2-t1)/1e6,sql_ms=sql,maintenance_ms=maint,materialize_ms=write,cache_ms=(t4-t3)/1e6,total_ms=(t4-t0)/1e6,correct=ok,max_error=err))
    db.close()
  pd.DataFrame(records).to_csv(out,mode='a',header=not out.exists(),index=False);print('stream',idx,len(records),flush=True)
 (P/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),sqlite=sqlite3.sqlite_version,numpy=np.__version__,reps=reps,streams=4,churn=churns,policies=policies,gate=gate,training='policy calibration only for fused; direct threshold 0.25 fixed before test',direct_tau=tau),indent=2))
if __name__=='__main__':main()
