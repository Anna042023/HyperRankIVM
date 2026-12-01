"""Independent synthetic SQLite same-prestate and symmetric storage experiment."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,sqlite3,time,json,itertools
from collections import Counter
from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'rank_maintenance'));import run as b
ns=time.perf_counter_ns;G=720;CH=[.01,.05,.10,.15,.20];SEEDS=[101,202,303,404];W=D=8

def init(seed,n):
 rng=np.random.default_rng(seed);bs=n//8
 return [tuple(sorted(rng.choice(np.arange((i%8)*bs,(i%8+1)*bs),3,replace=False))) for i in range(G)],rng.normal(size=(n,W*D))
def revision(gs,seed,step,layout,n):
 rng=np.random.default_rng(seed*10000+step);blocks=np.arange(G)%8;bs=n//8;m=max(1,round(G*CH[step%5]));queues=[rng.permutation(np.flatnonzero(blocks==(step+j)%8)) for j in range(8)];ix=(np.concatenate(queues) if layout=='C' else np.stack(queues).T.ravel())[:m];out=[]
 for i in ix:
  k=blocks[i];new=tuple(sorted(rng.choice(np.arange(k*bs,(k+1)*bs),3,replace=False)))
  while new==gs[i]:new=tuple(sorted(rng.choice(np.arange(k*bs,(k+1)*bs),3,replace=False)))
  out.append((int(i),new))
 return out

def truth(gs,v):
 c,ctr=b.counts(gs);r=b.rank_rows(c,np.arange(b.N));a=b.close(r);s,d,l=b.factors(a,v);return (c,r,a,s,d,l),ctr,b.output(s,d,l,v)
def new_db(ctr,half):
 db=sqlite3.connect(':memory:');db.execute('CREATE TABLE counts(i INTEGER,j INTEGER,c INTEGER,PRIMARY KEY(i,j)) WITHOUT ROWID')
 if half:db.execute('CREATE INDEX reverse_key ON counts(j,i)')
 db.executemany('INSERT INTO counts VALUES(?,?,?)',[(int(i),int(j),int(z)) for (i,j),z in ctr.items() if not half or i<=j]);db.commit();return db

def delta(gs,rev,half):
 c=Counter();rows=set()
 for k,new in rev:
  for grp,sgn in [(gs[k],-1),(new,1)]:
   for a,i in enumerate(grp):
    for j in (grp[a:] if half else grp):c[int(i),int(j)]+=sgn
  gs[k]=new
 dd=[]
 for (i,j),z in c.items():
  if z:dd.append((i,j,z));rows.add(i);rows.add(j)
 return dd,np.array(sorted(rows),dtype=int)
def features(st,rows):
 a,d=st[2],st[4];h=np.any(a[rows],axis=0) if len(rows) else np.zeros(b.N,bool);return len(rows)/b.N,float(h.mean()),float(np.any(h&(d==d.max())))
def physical(db,dd,rows,st,v,plan,half):
 c,r,a,s,d,l=st;t=ns();db.execute('BEGIN');db.executemany('INSERT INTO counts VALUES(?,?,?) ON CONFLICT(i,j) DO UPDATE SET c=c+excluded.c',dd);db.execute('DELETE FROM counts WHERE c=0');db.commit();t1=ns()
 if plan=='sparse':
  c1=c.copy()
  for i in rows:
   i=int(i);c1[i]=0;sql='SELECT j,c FROM counts WHERE i=? UNION ALL SELECT i,c FROM counts WHERE j=? AND i<j' if half else 'SELECT j,c FROM counts WHERE i=?'
   for j,z in db.execute(sql,(i,i) if half else (i,)):c1[i,j]=z
  r1=r.copy();r1[rows]=b.rank_rows(c1,rows);a1=b.close(r1);front=np.flatnonzero(np.any(a1!=a,axis=1));s1=s.copy();d1=d.copy();l1=l.copy()
  if len(front):s1[front],d1[front],l1[front]=b.factors(a1[front],v)
 else:
  c1=np.zeros_like(c)
  for i,j,z in db.execute('SELECT i,j,c FROM counts'):
   c1[i,j]=z
   if half:c1[j,i]=z
  r1=b.rank_rows(c1,np.arange(b.N));a1=b.close(r1);s1,d1,l1=b.factors(a1,v);front=np.flatnonzero(np.any(a1!=a,axis=1))
 t2=ns();out=b.output(s1,d1,l1,v);t3=ns();return (c1,r1,a1,s1,d1,l1),out,(t1-t)/1e6,(t2-t1)/1e6,(t3-t2)/1e6,len(front)
def execute(db,gs,rev,st,v,ex,z,half,policy,p=None):
 t0=ns();dd,rows=delta(gs,rev,half);t1=ns();u=len(rows)/b.N
 if policy=='fixed':plan='sparse'
 elif policy=='support':plan='sparse' if u<=p['tau'] else 'rebuild'
 elif policy=='joint':
  u,h,risk=features(st,rows);plan='sparse' if u+p['alpha']*h+p['beta']*risk<=p['cut'] else 'rebuild'
 else:plan=policy
 t2=ns();st1,out,sql,maint,write,front=physical(db,dd,rows,st,v,plan,half);t3=ns();err=float(np.max(np.abs(out-z)));ok=all(np.array_equal(x,y) for x,y in zip(st1[:3],ex[:3])) and err<1e-10
 # Check physical storage separately, outside timer.
 nrows=db.execute('SELECT count(*) FROM counts').fetchone()[0];assert ok and nrows==int(np.count_nonzero(np.triu(ex[0]) if half else ex[0])),(policy,half,err)
 u,h,risk=features(st,rows);return st1,dict(storage='half' if half else 'full',policy=policy,plan=plan,delta_keys=len(dd),stored_rows=nrows,support_fraction=u,old_neighbor_proxy=h,old_max_proxy=risk,frontier_fraction=front/b.N,width_changed=int(st1[4].max()!=st[4].max()),delta_ms=(t1-t0)/1e6,decision_ms=(t2-t1)/1e6,sql_ms=sql,maintenance_ms=maint,write_ms=write,total_ms=(t3-t0)/1e6,correct=ok,max_error=err)
def append(name,rows):
 f=P/name;pd.DataFrame(rows).to_csv(f,mode='a',header=not f.exists(),index=False)
def counterfactual(seed):
 idx=SEEDS.index(seed);n=128 if idx%2==0 else 256;b.N=n;gs,v=init(seed,n);rec=[]
 for step in range(20):
  st,ctr,_=truth(gs,v)
  for layout in ['C','D']:
   rev=revision(gs,seed,step,layout,n);target=list(gs)
   for k,new in rev:target[k]=new
   ex,_,z=truth(target,v);combos=list(itertools.product([False,True],['sparse','rebuild']))
   for rep in range(3):
    off=(idx+step+rep)%4
    for order,(half,pol) in enumerate(combos[off:]+combos[:off]):
     db=new_db(ctr,half);_,a=execute(db,list(gs),rev,st,v,ex,z,half,pol);db.close();rec.append(dict(seed=seed,split='calibration' if idx<2 else 'test',n=n,step=step,churn=CH[step%5],layout=layout,rep=rep,order=order,changed_groups=len(rev),**a))
  for k,new in revision(gs,seed,step,'C' if step%2==0 else 'D',n):gs[k]=new
 append('counterfactual.csv',rec);print('counterfactual',seed,len(rec),flush=True)
def calibrate():
 df=pd.read_csv(P/'counterfactual.csv');k=['seed','split','n','step','churn','layout'];a=df[df.storage=='half'];m=a.groupby(k+['plan']).total_ms.median().unstack().reset_index();f=a.groupby(k)[['support_fraction','old_neighbor_proxy','old_max_proxy','frontier_fraction','width_changed']].first().reset_index();m=m.merge(f,on=k);cal=m[m.split=='calibration']
 def loss(d,c):return float(np.mean(np.log(np.where(c,d['sparse'],d.rebuild)/np.minimum(d['sparse'],d.rebuild))))
 tau=min(np.arange(.05,1.01,.05),key=lambda t:loss(cal,cal.support_fraction<=t));_,alpha,beta,cut=min((loss(cal,cal.support_fraction+a*cal.old_neighbor_proxy+b*cal.old_max_proxy<=t),a,b,float(t)) for a,b,t in itertools.product([0,.25,.5,1],[0,.05,.10],np.arange(.05,2.16,.05)));p=dict(tau=float(tau),alpha=alpha,beta=beta,cut=cut,calibration_seeds=SEEDS[:2],test_seeds=SEEDS[2:]);(P/'selector.json').write_text(json.dumps(p,indent=2));m['support_plan']=np.where(m.support_fraction<=tau,'sparse','rebuild');m['joint_plan']=np.where(m.support_fraction+alpha*m.old_neighbor_proxy+beta*m.old_max_proxy<=cut,'sparse','rebuild');m['winner']=np.where(m['sparse']<m.rebuild,'sparse','rebuild');m.to_csv(P/'case_medians.csv',index=False);print(p)
def stream(seed,layout):
 p=json.loads((P/'selector.json').read_text());n=128 if seed==303 else 256;b.N=n;old,v=init(seed+1000,n);st0,ctr,_=truth(old,v);gs=list(old);steps=[];pols=[(False,'fixed'),(True,'fixed'),(True,'support'),(True,'joint')]
 for step in range(100):
  rev=revision(gs,seed+900,step,layout,n)
  for k,new in rev:gs[k]=new
  ex,_,z=truth(gs,v);steps.append((rev,ex,z))
 rec=[]
 for rep in range(2):
  off=(seed+rep+(layout=='D'))%4
  for order,(half,pol) in enumerate(pols[off:]+pols[:off]):
   db=new_db(ctr,half);gs=list(old);st=st0
   for step,(rev,ex,z) in enumerate(steps):
    st,a=execute(db,gs,rev,st,v,ex,z,half,pol,p);rec.append(dict(seed=seed,n=n,layout=layout,step=step,churn=CH[step%5],rep=rep,order=order,**a))
   db.close()
 append('streams.csv',rec);print('stream',seed,layout,len(rec),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='cf':counterfactual(int(sys.argv[2]))
 elif sys.argv[1]=='cal':calibrate()
 else:stream(int(sys.argv[2]),sys.argv[3])
