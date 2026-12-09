"""Validation-only CP-SAT polarity coordinates and native CDCL phase routing."""
import argparse,collections,itertools,json,os,random,re,sqlite3,threading,time,zlib
from pathlib import Path
from .cpsat_sat_worker import cp_model
from .research_pysat_backends import Solver
from .research_cpsat_guidance import repair_and_rank

CP_MODES=('native','hint10','remap','remap_repaired','remap_stable25','remap_stable50','remap_random','remap_positive')
CP_EXTRA=('route','route_random','route_positive','hint_random','hint_positive','remap_random_stable25','remap_random_stable50','remap_random_repaired')
PREFIX_CANDIDATES=('prefix_frontier1','prefix_frontier4','prefix_frontier8','prefix_stable1','prefix_stable4')
PREFIX_CONTROLS=tuple(f'prefix_{style}{control}{k}' for style in ('frontier','stable') for control in ('_random','_negative') for k in (1,4,8))+('prefix_degree4',)
CP_EXTRA=CP_EXTRA+PREFIX_CANDIDATES+PREFIX_CONTROLS
SAT_EXTRA=('random_stable25','random_stable50','random_repaired_seed','quality_gate02','quality_gate05')
SAT_MODES=('native','model_seed','repaired_seed','stable25','stable50','after256','native_after256','random_seed','local_repaired_seed','random_after256')

def assignment(n,clauses,phases,mode,fid):
 bits=[p>0 for p in phases];selected=list(range(n))
 if 'random' in mode:bits=random.Random(20261114+fid).choices([False,True],k=n)
 if mode in ('remap_positive','hint_positive'):bits=[True]*n
 if mode=='local_repaired_seed':bits=[False]*n
 if 'repaired' in mode:
  bits,_,_=repair_and_rank(clauses,[1 if x else -1 for x in bits],True)
 if 'stable' in mode:
  _,rank,_=repair_and_rank(clauses,[1 if x else -1 for x in bits],False)
  fraction=.25 if mode.endswith('25') else .5;selected=rank[:max(1,int(n*fraction))]
 return list(map(bool,bits)),selected

def transform(clauses,mask):
 return [[-lit if mask[abs(lit)-1] else lit for lit in c] for c in clauses]

def route_active(policy,n,clauses,phases):
 k=max((len(c) for c in clauses),default=0)
 family=str(k)+'SAT'
 if policy['family']!='all' and family!=policy['family']:return False
 if n>policy['max_variables']:return False
 bad=sum(not any((phases[abs(l)-1]>0)==(l>0) for l in c) for c in clauses)
 return bad/max(1,len(clauses))<=policy['max_bad_fraction']

def solve_cp(fid,n,clauses,phases,mode,timeout):
 start=time.perf_counter();requested=mode;routed=False
 if mode.startswith('route'):
  path=os.environ.get('DIBS_CP_ROUTE_FILE')
  if not path:raise ValueError('Route requires a frozen train-calibrated policy')
  policy=json.loads(Path(path).read_text());routed=route_active(policy,n,clauses,phases)
  mode=policy['action'] if routed else 'native'
  if routed and requested=='route_random':mode='remap_random_repaired' if mode=='remap_repaired' else 'remap_random'
  if routed and requested=='route_positive':
   phases=[1]*n;mode='remap_repaired' if mode=='remap_repaired' else 'remap'
 mask=[False]*n;bits,selected=assignment(n,clauses,phases,'model_seed' if mode.startswith('prefix') else mode,fid)
 if mode.startswith('remap'):
  for i in selected:mask[i]=bits[i]
 model=cp_model.CpModel();x=[model.new_bool_var(f'y{i}') for i in range(n)]
 for c in transform(clauses,mask):model.add_bool_or([x[l-1] if l>0 else ~x[-l-1] for l in c])
 if mode.startswith('hint'):
  for i,b in enumerate(bits):model.add_hint(x[i],int(b))
 prefix=False
 if mode.startswith('prefix'):
  prefix=True;k=int(re.search(r'[0-9]+$',mode)[0]);degree=[0]*n;frontier=[0]*n
  for c in clauses:
   bad=not any(bits[abs(l)-1]==(l>0) for l in c)
   for l in c:
    degree[abs(l)-1]+=1
    if bad:frontier[abs(l)-1]+=1
  if 'stable' in mode:_,order,_=repair_and_rank(clauses,phases,False)
  elif 'degree' in mode:order=sorted(range(n),key=lambda i:(-degree[i],i))
  else:order=sorted(range(n),key=lambda i:(-frontier[i],-degree[i],i))
  selected=order[:min(k,n)];random_bits=random.Random(20261116+fid).choices([False,True],k=n)
  for i in selected:
   value=random_bits[i] if '_random' in mode else False if '_negative' in mode or 'degree' in mode else bits[i]
   model.add_decision_strategy([x[i]],cp_model.CHOOSE_FIRST,cp_model.SELECT_MAX_VALUE if value else cp_model.SELECT_MIN_VALUE)
 solver=cp_model.CpSolver();p=solver.parameters;p.num_search_workers=1;p.random_seed=0
 p.max_time_in_seconds=timeout;p.hint_conflict_limit=10;p.repair_hint=False;p.search_branching=cp_model.PARTIAL_FIXED_SEARCH if prefix else cp_model.AUTOMATIC_SEARCH
 # Same native default in both arms; saved/rephased signs remain native.
 p.initial_polarity=p.POLARITY_FALSE
 search=time.perf_counter();status=solver.solve(model);end=time.perf_counter()
 if status==cp_model.MODEL_INVALID:raise ValueError('Invalid model')
 result='SAT' if status in (cp_model.OPTIMAL,cp_model.FEASIBLE) else 'UNSAT' if status==cp_model.INFEASIBLE else 'TIMEOUT'
 if result=='SAT':
  values=[bool(solver.value(x[i]))!=mask[i] for i in range(n)]
  assert all(any(values[abs(l)-1]==(l>0) for l in c) for c in clauses)
 return dict(id=fid,engine='CP-SAT',variant=requested,status=result,actual_policy=mode,route_active=routed,work_ms=(end-start)*1000,
  search_ms=(end-search)*1000,branches=solver.num_branches,conflicts=solver.num_conflicts,
  changed_coordinates=sum(mask),advice_variables=len(selected) if mode!='native' else 0)

def solve_sat(backend,fid,n,clauses,phases,mode,timeout):
 start=time.perf_counter();bits,selected=assignment(n,clauses,phases,mode,fid)
 gate_pass=True
 if mode.startswith('quality_gate'):
  bad=sum(not any(bits[abs(l)-1]==(l>0) for l in c) for c in clauses)
  gate_pass=bad/max(1,len(clauses))<=(.02 if mode.endswith('02') else .05)
 prepared=time.perf_counter()
 routed=mode.endswith('after256');advised=False;checkpoint_reached=False;expired=threading.Event()
 with Solver(name=backend,bootstrap_with=clauses) as solver:
  built=time.perf_counter()
  def advise():solver.set_phases([(i+1)*(1 if bits[i] else -1) for i in selected])
  if mode!='native' and not routed and gate_pass:advise();advised=True
  def interrupt():expired.set();solver.interrupt()
  timer=threading.Timer(timeout,interrupt);timer.daemon=True;timer.start();search=time.perf_counter()
  try:
   if routed:solver.conf_budget(256)
   result=solver.solve_limited(expect_interrupt=True)
   if routed and result is None and not expired.is_set():
    checkpoint_reached=True;solver.conf_budget(-1)
    if mode!='native_after256':advise();advised=True
    result=solver.solve_limited(expect_interrupt=True)
  finally:timer.cancel();timer.join()
  end=time.perf_counter();status='TIMEOUT' if result is None else 'SAT' if result else 'UNSAT'
  if result:
   values={abs(l):l>0 for l in solver.get_model()}
   assert all(any(values[abs(l)]==(l>0) for l in c) for c in clauses)
  counters=solver.accum_stats()
 return dict(id=fid,engine=backend,variant=mode,status=status,work_ms=(end-start)*1000,
  search_ms=(end-search)*1000,prepare_ms=(prepared-start)*1000,construction_ms=(built-prepared)*1000,
  setup_ms=(search-built)*1000,timeout_overrun_ms=max(0,(end-search-timeout)*1000) if result is None else 0,
  advice_used=advised,gate_pass=gate_pass,checkpoint_reached=checkpoint_reached,**counters)

def check(backend):
 modes=CP_MODES+CP_EXTRA if backend=='cpsat' else SAT_MODES+SAT_EXTRA;rng=random.Random(15)
 for k in range(12):
  cs=[[]] if k==0 else [[1],[-1]] if k==1 else [[rng.choice([-1,1])*rng.randrange(1,5) for j in range(3)] for i in range(20)]
  truth=lambda c,b:all(any(b[abs(l)-1]==(l>0) for l in cc) for cc in c)
  models=sum(truth(cs,b) for b in itertools.product([False,True],repeat=4))
  for mask in itertools.product([False,True],repeat=4):
   mapped=transform(cs,mask)
   assert all(truth(cs,b)==truth(mapped,[b[i]!=mask[i] for i in range(4)]) for b in itertools.product([False,True],repeat=4))
  for mode in modes:
   if mode.startswith('route'):continue
   r=solve_cp(k,4,cs,[1,-1,1,-1],mode,1) if backend=='cpsat' else solve_sat(backend,k,4,cs,[1,-1,1,-1],mode,1)
   assert r['status']==('SAT' if models else 'UNSAT'),r
 print('PASS',backend,'truth/bijection and all policy paths',flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--backend',choices=['cpsat','g42','maplechrono'],required=True)
 p.add_argument('--predictions',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--manifest',type=Path);p.add_argument('--split',choices=['train','validation'],default='validation');p.add_argument('--route-policy',type=Path);p.add_argument('--timeout',type=float,default=2);p.add_argument('--modes',nargs='+');p.add_argument('--check-only',action='store_true')
 a=p.parse_args()
 if a.route_policy:os.environ['DIBS_CP_ROUTE_FILE']=str(a.route_policy.resolve())
 check(a.backend)
 if a.check_only:return
 modes=tuple(a.modes or (CP_MODES if a.backend=='cpsat' else SAT_MODES));allowed=CP_MODES+CP_EXTRA if a.backend=='cpsat' else SAT_MODES+SAT_EXTRA
 assert set(modes)<=set(allowed);a.output.mkdir(parents=True,exist_ok=True)
 root=Path('experiments/sat/results/diffusionsat_repro_20261110');manifest=a.manifest or root/'speed_research_20261112/validation_manifest.json'
 ids=json.loads(manifest.read_text())['formula_ids'];pred={r['id']:r for r in map(json.loads,a.predictions.read_text().splitlines())};assert set(ids)==set(pred)
 db=sqlite3.connect('file:experiments/sat/data/cadical_v2/combined_sat.sqlite?mode=ro',uri=True)
 config=dict(backend=a.backend,split=a.split,route_policy=json.loads(a.route_policy.read_text()) if a.route_policy else None,timeout=a.timeout,modes=modes,predictions=str(a.predictions.resolve()),ids=ids,phase_policy='CP-SAT bijective polarity coordinates; CDCL native phase seeding/stagnation handoff; all constraints retained')
 config=json.loads(json.dumps(config));cp=a.output/'configuration.json'
 if cp.exists() and json.loads(cp.read_text())!=config:raise ValueError('Configuration mismatch on resume')
 cp.write_text(json.dumps(config,indent=2));path=a.output/'results.jsonl'
 rows=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else [];done={(r['id'],r['variant']) for r in rows}
 for offset,fid in enumerate(ids):
  split,n,blob=db.execute('SELECT split,variables,cnf_zlib FROM formulas WHERE id=?',(fid,)).fetchone();assert split==a.split
  clauses=[];pending=[]
  for line in zlib.decompress(blob).decode().splitlines():
   if not line.strip() or line.lstrip().startswith(('c','p')):continue
   for lit in map(int,line.split()):
    if lit:pending.append(lit)
    else:clauses.append(pending);pending=[]
  for mode in modes[offset%len(modes):]+modes[:offset%len(modes)]:
   if (fid,mode) in done:continue
   r=solve_cp(fid,n,clauses,pred[fid]['phases'],mode,a.timeout) if a.backend=='cpsat' else solve_sat(a.backend,fid,n,clauses,pred[fid]['phases'],mode,a.timeout)
   learned=(mode.startswith(('route','prefix')) and mode!='prefix_degree4') or mode not in ('native','native_after256','local_repaired_seed','remap_positive','hint_positive') and 'random' not in mode
   if mode=='prefix_degree4':learned=False
   r['model_ms']=pred[fid]['model_and_data_ms_share'] if learned else 0.;r['total_ms']=r['work_ms']+r['model_ms'];rows.append(r)
   with path.open('a') as f:f.write(json.dumps(r)+'\n')
  assert len({r['status'] for r in rows if r['id']==fid and r['status']!='TIMEOUT'})<=1
  print(a.backend,offset+1,len(ids),flush=True)
 summary={}
 native={r['id']:r for r in rows if r['variant']=='native'}
 for mode in modes:
  rs=[r for r in rows if r['variant']==mode];common=[r for r in rs if r['status']!='TIMEOUT' and native.get(r['id'],{}).get('status') in ('SAT','UNSAT')]
  entry=dict(count=len(rs),statuses=dict(collections.Counter(r['status'] for r in rs)),total_seconds=sum(r['total_ms'] for r in rs)/1000,work_seconds=sum(r['work_ms'] for r in rs)/1000,jointly_solved=len(common))
  entry['matched_counters']={}
  for key in ['branches','decisions','conflicts','propagations','restarts']:
   if common and all(r.get(key) is not None and native[r['id']].get(key) is not None for r in common):
    b=sum(native[r['id']][key] for r in common);g=sum(r[key] for r in common)
    entry['matched_counters'][key]=dict(native=b,guided=g,reduction=1-g/b if b else None)
  summary[mode]=entry
 (a.output/'summary.json').write_text(json.dumps(summary,indent=2));(a.output/'COMPLETE').touch();print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
