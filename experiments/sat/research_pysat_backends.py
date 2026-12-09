"""Validation screening of six native CDCL engines with releasable phase seeds."""
import argparse,collections,itertools,json,os,random,sqlite3,sys,tempfile,threading,time,zlib
from pathlib import Path
sys.path.insert(0,os.environ.get('DIBS_PYSAT_PATH',str(Path(__file__).parent/'solvers/pysat_py')))
import pysat
from pysat.solvers import Solver
from .research_cpsat_guidance import repair_and_rank
BACKENDS=('g4','g42','maplechrono','maplesat','mergesat3','m22')
VARIANTS=('native','model_seed','repaired_seed','random_seed','local_repaired_seed')
def solve(backend,n,clauses,phases,mode,timeout):
 start=time.perf_counter()
 if mode=='random_seed':phases=random.Random(20261112).choices([-1,1],k=n)
 if 'repaired' in mode:
  initial=[-1]*n if mode=='local_repaired_seed' else phases
  bits,_,_=repair_and_rank(clauses,initial,True);phases=[1 if b else -1 for b in bits]
 with Solver(name=backend,bootstrap_with=clauses) as solver:
  if mode!='native':solver.set_phases([(i+1)*p for i,p in enumerate(phases)])
  timer=threading.Timer(timeout,solver.interrupt);timer.daemon=True;timer.start()
  try:result=solver.solve_limited(expect_interrupt=True)
  finally:timer.cancel();timer.join()
  wall_ms=(time.perf_counter()-start)*1000
  status='TIMEOUT' if result is None else 'SAT' if result else 'UNSAT'
  if result:
   model={abs(l):l>0 for l in solver.get_model()}
   assert all(any(model[abs(l)]==(l>0) for l in c) for c in clauses)
  stats=solver.accum_stats()
 return dict(backend=backend,variant=mode,status=status,work_ms=wall_ms,**stats)
def check():
 rng=random.Random(74)
 for k in range(12):
  cs=[[]] if k==0 else [[1],[-1]] if k==1 else [[rng.choice([-1,1])*rng.randrange(1,5) for _ in range(3)] for _ in range(20)]
  truth=any(all(any(b[abs(l)-1]==(l>0) for l in c) for c in cs) for b in itertools.product([False,True],repeat=4))
  for backend in BACKENDS:
   for mode in VARIANTS:
    r=solve(backend,4,cs,[1,-1,1,-1],mode,1);assert r['status']==('SAT' if truth else 'UNSAT'),r
 print('PASS 360 backend/phase checks against exhaustive truth',flush=True)
def main():
 a=argparse.ArgumentParser();a.add_argument('--output',type=Path,required=True);a.add_argument('--check-only',action='store_true');a=a.parse_args();check()
 if a.check_only:return
 a.output.mkdir(parents=True,exist_ok=True)
 (a.output/'configuration.json').write_text(json.dumps(dict(backends=BACKENDS,variants=VARIANTS,pysat_version=pysat.__version__,split='validation',timeout=2,phase_policy='seed once; native phase-saving may override; no assumptions or fixed assignments'),indent=2))
 root=Path('experiments/sat/results/diffusionsat_repro_20261110')
 ids=json.loads((root/'speed_research_20261112/validation_manifest.json').read_text())['formula_ids']
 preds={r['id']:r for r in map(json.loads,(root/'speed_research_20261112/compiled_s8_n60000.jsonl').read_text().splitlines())}
 db=sqlite3.connect('file:experiments/sat/data/cadical_v2/combined_sat.sqlite?mode=ro',uri=True)
 for backend in BACKENDS:
  folder=a.output/backend;folder.mkdir(exist_ok=True)
  if (folder/'COMPLETE').exists():continue
  path=folder/'results.jsonl';rows=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else [];done={(r['id'],r['variant']) for r in rows}
  for k,fid in enumerate(ids):
   split,n,blob=db.execute('SELECT split,variables,cnf_zlib FROM formulas WHERE id=?',(fid,)).fetchone();assert split=='validation'
   clauses=[];pending=[]
   for line in zlib.decompress(blob).decode().splitlines():
    if not line.strip() or line.lstrip().startswith(('c','p')):continue
    for lit in map(int,line.split()):
     if lit:pending.append(lit)
     else:clauses.append(pending);pending=[]
   for mode in VARIANTS[k%5:]+VARIANTS[:k%5]:
    if (fid,mode) in done:continue
    row=solve(backend,n,clauses,preds[fid]['phases'],mode,2);row['id']=fid
    row['model_ms']=preds[fid]['model_and_data_ms_share'] if mode in ('model_seed','repaired_seed') else 0
    row['total_ms']=row['work_ms']+row['model_ms'];rows.append(row)
    with path.open('a') as f:f.write(json.dumps(row)+'\n')
   assert len({r['status'] for r in rows if r['id']==fid and r['status']!='TIMEOUT'})<=1
   print(backend,k+1,len(ids),flush=True)
  summary={v:dict(count=sum(r['variant']==v for r in rows),statuses=dict(collections.Counter(r['status'] for r in rows if r['variant']==v)),total_seconds=sum(r['total_ms'] for r in rows if r['variant']==v)/1000) for v in VARIANTS}
  (folder/'summary.json').write_text(json.dumps(summary,indent=2));(folder/'COMPLETE').touch();print(json.dumps({backend:summary}),flush=True)
 (a.output/'COMPLETE').touch()
if __name__=='__main__':main()
