"""Durable SQLite WAL experiment, same selected plans, independently checked. Synthetic only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import sys,sqlite3,time,json,tempfile,platform
from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
import importlib.util
spec=importlib.util.spec_from_file_location('storage_reference',P.parent/'symmetric_storage'/'run.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
b=old.b; ns=time.perf_counter_ns

def direct_init(ex):
 c,r,a,s,d,l=ex
 return [set(np.flatnonzero(x)) for x in r],[set(np.flatnonzero(x)) for x in a],s.copy(),d.copy(),l.copy()

def ranked(items,i):
 if not any(j==i for j,z in items):items.append((i,0))
 return set(j for j,z in sorted(items,key=lambda x:(-x[1],x[0]))[:b.B])

def direct(db,dd,rows,st,v,plan):
 r,a,s,d,l=st;t=ns();db.execute('BEGIN');db.executemany('INSERT INTO counts VALUES(?,?,?) ON CONFLICT(i,j) DO UPDATE SET c=c+excluded.c',dd);db.execute('DELETE FROM counts WHERE c=0');db.commit();t1=ns()
 if plan=='sparse':
  pairs=set();updates={}
  for i0 in rows:
   i=int(i0)
   items=list(db.execute('SELECT j,c FROM counts WHERE i=? UNION ALL SELECT i,c FROM counts WHERE j=? AND i<j',(i,i)))
   new=ranked(items,i);updates[i]=new
   for j in new^r[i]:
    if i!=j:pairs.add((min(i,j),max(i,j)))
  for i,new in updates.items():r[i]=new
  front=set()
  for i,j in pairs:
   present=j in r[i] or i in r[j];prev=j in a[i]
   if present!=prev:
    if present:a[i].add(j);a[j].add(i)
    else:a[i].remove(j);a[j].remove(i)
    front.update((i,j))
 else:
  lists=[[] for _ in range(b.N)]
  for i,j,z in db.execute('SELECT i,j,c FROM counts'):
   lists[i].append((j,z))
   if i!=j:lists[j].append((i,z))
  r=[ranked(x,i) for i,x in enumerate(lists)];a=[{i}|set(x) for i,x in enumerate(r)]
  for i,x in enumerate(r):
   for j in x:a[j].add(i)
  front=range(b.N)
 for i in front:
  ix=sorted(a[i]);s[i]=v[ix].sum(axis=0);d[i]=len(ix);l[i]=ix[-1]
 t2=ns();out=b.output(s,d,l,v);t3=ns()
 return (r,a,s,d,l),out,(t1-t)/1e6,(t2-t1)/1e6,(t3-t2)/1e6

def connect(path,ctr,half):
 db=sqlite3.connect(path);db.execute('PRAGMA page_size=4096');assert db.execute('PRAGMA journal_mode=WAL').fetchone()[0]=='wal';db.execute('PRAGMA synchronous=FULL');db.execute('PRAGMA wal_autocheckpoint=0');db.execute('CREATE TABLE counts(i INTEGER,j INTEGER,c INTEGER,PRIMARY KEY(i,j)) WITHOUT ROWID')
 if half:db.execute('CREATE INDEX reverse_key ON counts(j,i)')
 db.executemany('INSERT INTO counts VALUES(?,?,?)',[(int(i),int(j),int(z)) for (i,j),z in ctr.items() if not half or i<=j]);db.commit();db.execute('PRAGMA wal_checkpoint(TRUNCATE)');return db

def check(db,st,ex,out,z,half,is_direct):
 c=np.zeros_like(ex[0])
 for i,j,x in db.execute('SELECT i,j,c FROM counts'):
  c[i,j]=x
  if half:c[j,i]=x
 assert np.array_equal(c,ex[0]);err=float(np.max(np.abs(out-z)))
 if is_direct:
  assert all(x==set(np.flatnonzero(y)) for x,y in zip(st[0],ex[1]));assert all(x==set(np.flatnonzero(y)) for x,y in zip(st[1],ex[2]));assert np.array_equal(st[3],ex[4]);assert np.array_equal(st[4],ex[5])
 else: assert all(np.array_equal(x,y) for x,y in zip(st[:3],ex[:3])) and np.array_equal(st[4],ex[4])
 assert err<1e-10,err;return err

def main():
 allrows=[];tot=[];modes=['full_dense','half_dense','half_direct'];seeds=[505,606,707,808];steps_n=50; reps=2
 for idx,seed in enumerate(seeds):
  n=128 if idx<2 else 256;layout='C' if idx%2==0 else 'D';b.N=n;gs0,v=old.init(seed,n);st0,ctr,_=old.truth(gs0,v);gs=list(gs0);steps=[]
  for step in range(steps_n):
   rev=old.revision(gs,seed,step,layout,n)
   for i,g in rev:gs[i]=g
   ex,_,z=old.truth(gs,v);steps.append((rev,ex,z))
  for rep in range(reps):
   off=(idx+rep)%len(modes)
   for order,mode in enumerate(modes[off:]+modes[:off]):
    half=mode!='full_dense';is_direct=mode=='half_direct';rows0=[]
    with tempfile.TemporaryDirectory(dir=P) as tmp:
     path=Path(tmp)/'counts.db';db=connect(str(path),ctr,half);gs=list(gs0);st=direct_init(st0) if is_direct else tuple(x.copy() for x in st0)
     for step,(rev,ex,z) in enumerate(steps):
      t0=ns();dd,rows=old.delta(gs,rev,half);t1=ns();plan='sparse' if len(rows)/n<=.65 else 'rebuild';t2=ns()
      if is_direct:st,out,sql,maint,write=direct(db,dd,rows,st,v,plan)
      else:st,out,sql,maint,write,front=old.physical(db,dd,rows,st,v,plan,half)
      t3=ns();err=check(db,st,ex,out,z,half,is_direct)
      rows0.append(dict(seed=seed,n=n,layout=layout,rep=rep,order=order,mode=mode,step=step,churn=old.CH[step%5],plan=plan,delta_keys=len(dd),support_fraction=len(rows)/n,delta_ms=(t1-t0)/1e6,decision_ms=(t2-t1)/1e6,sql_ms=sql,maintenance_ms=maint,write_ms=write,total_ms=(t3-t0)/1e6,correct=True,max_error=err))
     wal=Path(str(path)+'-wal').stat().st_size;page=db.execute('PRAGMA page_size').fetchone()[0];t=ns();ck=db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone();checkpoint_ms=(ns()-t)/1e6;assert ck[0]==0;size=path.stat().st_size;stats=dict(db.execute('SELECT name,sum(pgsize) FROM dbstat GROUP BY name'));db.close()
     tot.append(dict(seed=seed,n=n,layout=layout,rep=rep,mode=mode,request_ms=sum(x['total_ms'] for x in rows0),checkpoint_ms=checkpoint_ms,wal_bytes=wal,wal_frames=(wal-32)//(page+24) if wal else 0,db_bytes=size,table_bytes=stats.get('counts',0),reverse_index_bytes=stats.get('reverse_key',0)))
    allrows.extend(rows0);pd.DataFrame(allrows).to_csv(P/'timings.csv',index=False);pd.DataFrame(tot).to_csv(P/'streams.csv',index=False);print(seed,rep,mode,len(allrows),flush=True)
 (P/'environment.json').write_text(json.dumps(dict(sqlite=sqlite3.sqlite_version,python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),journal='WAL',synchronous='FULL',wal_autocheckpoint=0,filesystem='container filesystem; physical device writes unobserved',seeds=seeds,reps=reps,steps=steps_n,threshold=.65),indent=2))
if __name__=='__main__':main()
