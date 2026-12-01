"""Controlled SQLite replay with full reconstruction checks."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
import sqlite3, numpy as np, pandas as pd, time, itertools, platform, json
from pathlib import Path
from collections import Counter
P=Path(__file__).resolve().parent
CHURN=[.01,.05,.20,.30,.40,.50,.60,.70,.80]; B=8; N=128; W=16; D=16; REPS=3

def groups(rng,g,layout):
    out=[]
    for _ in range(g):
        k=rng.integers(0,8); pool=np.arange(N) if layout=='uniform' else np.arange(k*16,(k+1)*16)
        out.append(tuple(sorted(rng.choice(pool,size=int(rng.integers(2,5)),replace=False).tolist())))
    return out

def counts(gs):
    c=Counter((i,j) for grp in gs for i in grp for j in grp); a=np.zeros((N,N),np.int64)
    for (i,j),v in c.items():a[i,j]=v
    return a,c

def rank_rows(c, rows):
    out=np.zeros((len(rows),N),bool)
    for k,i in enumerate(rows):
        js=np.flatnonzero((c[i]>0)|(np.arange(N)==i)); order=np.lexsort((js,-c[i,js]));out[k,js[order[:B]]]=True
    return out

def close(r):
    a=r|r.T;np.fill_diagonal(a,True);return a

def factors(a,v):
    deg=a.sum(1);last=N-1-np.argmax(a[:,::-1],axis=1); s=a.astype(float)@v
    return s,deg,last

def output(s,deg,last,v):
    k=deg.max();return (s+(k-deg)[:,None]*v[last])/k

def conn(counter):
    db=sqlite3.connect(':memory:');db.execute('CREATE TABLE counts(i INTEGER,j INTEGER,c INTEGER,PRIMARY KEY(i,j)) WITHOUT ROWID');db.executemany('INSERT INTO counts VALUES(?,?,?)',[(i,j,v) for (i,j),v in counter.items()]);db.commit();return db

def run(db,delta,c0,r0,a0,s0,deg0,last0,v,plan):
    t=time.perf_counter_ns();db.execute('BEGIN');db.executemany('INSERT INTO counts VALUES(?,?,?) ON CONFLICT(i,j) DO UPDATE SET c=c+excluded.c',delta);db.execute('DELETE FROM counts WHERE c=0');db.commit();t1=time.perf_counter_ns()
    if plan=='sparse':
        rows=np.unique([i for i,j,z in delta]);c=c0.copy()
        for i in rows:
            c[i]=0
            for j,z in db.execute('SELECT j,c FROM counts WHERE i=?',(int(i),)):c[i,j]=z
        r=r0.copy();r[rows]=rank_rows(c,rows);a=close(r);changed=np.flatnonzero(np.any(a!=a0,axis=1));s=s0.copy();deg=deg0.copy();last=last0.copy()
        if len(changed):s[changed],deg[changed],last[changed]=factors(a[changed],v)
    else:
        c=np.zeros_like(c0)
        for i,j,z in db.execute('SELECT i,j,c FROM counts'):c[i,j]=z
        r=rank_rows(c,np.arange(N));a=close(r);s,deg,last=factors(a,v)
    t2=time.perf_counter_ns();z=output(s,deg,last,v);t3=time.perf_counter_ns()
    return (t1-t)/1e6,(t2-t1)/1e6,(t3-t2)/1e6,(t3-t)/1e6,c,r,a,z

def main():
    records=[];cases=[]
    for seed,layout,g in itertools.product([11,23,47],['uniform','clustered'],[180,720,1800]):
        rng=np.random.default_rng(seed*100000+g+(1 if layout=='clustered' else 0));gs=groups(rng,g,layout); c0,ctr=counts(gs);r0=rank_rows(c0,np.arange(N));a0=close(r0);v=rng.normal(size=(N,W*D));s0,deg0,last0=factors(a0,v)
        for churn in CHURN:
            m=max(1,round(g*churn));ix=rng.choice(g,m,replace=False);new=groups(rng,m,layout);changed=list(gs)
            for i,grp in zip(ix,new):changed[i]=grp
            c1,ctr1=counts(changed);delta=[(int(i),int(j),int(c1[i,j]-c0[i,j])) for i,j in zip(*np.nonzero(c1-c0))];r1=rank_rows(c1,np.arange(N));a1=close(r1);s1,d1,l1=factors(a1,v);z1=output(s1,d1,l1,v);z0=output(s0,deg0,last0,v);front=np.flatnonzero(np.any(a0!=a1,axis=1));affected=np.unique([i for i,j,z in delta]);unchanged=np.all(a0==a1,axis=1);num_changed=np.any(np.abs(z1-z0)>1e-10,axis=1)
            cid=f'{seed}-{layout}-{g}-{churn:.2f}';split='calibration' if seed in (11,23) and layout=='uniform' and g in (180,720) else 'test'
            cases.append(dict(case=cid,seed=seed,layout=layout,groups=g,churn=churn,split=split,delta_keys=len(delta),affected_rows=len(affected),old_nnz=np.count_nonzero(c0),old_width=deg0.max(),old_affected_degree=deg0[affected].sum(),output_elements=N*W*D,actual_frontier=len(front),actual_frontier_degree=d1[front].sum(),width_changed=int(d1.max()!=deg0.max()),unchanged_rows_numeric_changed=np.sum(unchanged&num_changed)))
            for rep in range(REPS):
                for order,plan in enumerate(['sparse','rebuild'] if rep%2==0 else ['rebuild','sparse']):
                    db=conn(ctr);sql,maint,write,total,c,r,a,z=run(db,delta,c0,r0,a0,s0,deg0,last0,v,plan);db.close();err=float(np.max(np.abs(z-z1)));correct=bool(np.array_equal(c,c1) and np.array_equal(r,r1) and np.array_equal(a,a1) and err<1e-10);assert correct,(cid,plan,err)
                    records.append(dict(case=cid,rep=rep,order=order,plan=plan,sql_ms=sql,maintenance_ms=maint,materialize_ms=write,total_ms=total,correct=correct,max_error=err))
        print(seed,layout,g,flush=True)
    pd.DataFrame(cases).to_csv(P/'cases.csv',index=False);pd.DataFrame(records).to_csv(P/'timings.csv',index=False)
    (P/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),sqlite=sqlite3.sqlite_version,numpy=np.__version__,platform=platform.platform(),n=N,w=W,d=D,b=B,repetitions=REPS),indent=2))
if __name__=='__main__':main()
