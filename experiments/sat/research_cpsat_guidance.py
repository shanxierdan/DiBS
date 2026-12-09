"""Validation-only hint budget/structure study, isolated from frozen test workers."""
import argparse, collections, json, random, sqlite3, time, zlib
from pathlib import Path
from .cpsat_sat_worker import cp_model

VARIANTS=('native','hint10','hint0','hint1','hint50','partial25','repaired_hint','repaired_local')

def repair_and_rank(clauses,phases,repair=False):
 bits=[int(p>0) for p in phases];occ=[set() for _ in bits]
 for ci,c in enumerate(clauses):
  for lit in c:occ[abs(lit)-1].add(ci)
 def score(ci):return any(bool(bits[abs(l)-1])==(l>0) for l in clauses[ci])
 good=[score(ci) for ci in range(len(clauses))]
 def gain(i):
  before=sum(good[ci] for ci in occ[i]);bits[i]^=1
  after=sum(score(ci) for ci in occ[i]);bits[i]^=1
  return after-before
 if repair:
  # One bounded coordinate sweep; flips only reduce violated clauses.
  for i in range(len(bits)):
   if gain(i)>0:
    bits[i]^=1
    for ci in occ[i]:good[ci]=score(ci)
 # Stable flips are costly: use this structural support, not claimed model confidence.
 ranking=sorted(range(len(bits)),key=lambda i:(gain(i),i))
 return bits,ranking,sum(not v for v in good)

def solve(fid,n,clauses,phases,variant,timeout):
 start=time.perf_counter();hint=variant!='native'
 source=[-1]*n if variant=='repaired_local' else phases
 if variant=='partial25' or variant.startswith('repaired'):
  bits,rank,bad=repair_and_rank(clauses,source,variant.startswith('repaired'))
 elif hint:bits=[int(v>0) for v in source];rank=list(range(n));bad=None
 else:bits=[];rank=[];bad=None
 preprocessing_ms=(time.perf_counter()-start)*1000
 model=cp_model.CpModel();x=[model.new_bool_var(f'x{i}') for i in range(n)]
 for c in clauses:model.add_bool_or([x[l-1] if l>0 else ~x[-l-1] for l in c])
 selected=rank[:max(1,n//4)] if variant=='partial25' else range(n)
 if hint:
  for i in selected:model.add_hint(x[i],bits[i])
 solver=cp_model.CpSolver();p=solver.parameters
 p.num_search_workers=1;p.random_seed=0;p.max_time_in_seconds=timeout
 p.hint_conflict_limit={'hint0':0,'hint1':1,'hint50':50}.get(variant,10)
 p.repair_hint=False;p.search_branching=cp_model.AUTOMATIC_SEARCH
 status=solver.solve(model);elapsed=(time.perf_counter()-start)*1000
 if status==cp_model.MODEL_INVALID:raise ValueError('Invalid model')
 result='SAT' if status in (cp_model.OPTIMAL,cp_model.FEASIBLE) else 'UNSAT' if status==cp_model.INFEASIBLE else 'TIMEOUT'
 if result=='SAT':
  values=[solver.value(v) for v in x]
  assert all(any(bool(values[abs(l)-1])==(l>0) for l in c) for c in clauses)
 return dict(id=fid,variant=variant,status=result,work_ms=elapsed,preprocessing_ms=preprocessing_ms,
  clauses_violated_in_hint=bad,hint_count=len(list(selected)) if hint else 0,
  branches=solver.num_branches,conflicts=solver.num_conflicts)

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
 p.add_argument('--timeout',type=float,default=2);p.add_argument('--limit',type=int)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 root=Path('experiments/sat/results/diffusionsat_repro_20261110')
 manifest=root/'speed_research_20261112/validation_manifest.json'
 ids=json.loads(manifest.read_text())['formula_ids']
 if a.limit:ids=ids[:a.limit]
 preds={r['id']:r for r in map(json.loads,(root/'speed_research_20261112/compiled_s8_n60000.jsonl').read_text().splitlines())}
 db=sqlite3.connect('file:experiments/sat/data/cadical_v2/combined_sat.sqlite?mode=ro',uri=True)
 path=a.output/'results.jsonl';rows=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
 done={(r['id'],r['variant']) for r in rows}
 solve(0,2,[[1,2],[-1,2]],[1,-1],'native',1)
 for k,fid in enumerate(ids):
  split,n,blob=db.execute('SELECT split,variables,cnf_zlib FROM formulas WHERE id=?',(fid,)).fetchone();assert split=='validation'
  clauses=[];pending=[]
  for line in zlib.decompress(blob).decode().splitlines():
   if not line.strip() or line.lstrip().startswith(('c','p')):continue
   for lit in map(int,line.split()):
    if lit:pending.append(lit)
    else:clauses.append(pending);pending=[]
  variants=VARIANTS[k%len(VARIANTS):]+VARIANTS[:k%len(VARIANTS)]
  for v in variants:
   if (fid,v) in done:continue
   row=solve(fid,n,clauses,preds[fid]['phases'],v,a.timeout)
   learned=v not in ('native','repaired_local')
   row['model_ms']=preds[fid]['model_and_data_ms_share'] if learned else 0
   row['total_ms']=row['work_ms']+row['model_ms']
   with path.open('a') as f:f.write(json.dumps(row)+'\n')
   rows.append(row)
  solved={r['status'] for r in rows if r['id']==fid and r['status']!='TIMEOUT'}
  assert len(solved)<=1
  print(k+1,len(ids),fid,flush=True)
 summary={v:dict(count=sum(r['variant']==v for r in rows),
  statuses=dict(collections.Counter(r['status'] for r in rows if r['variant']==v)),
  total_seconds=sum(r['total_ms'] for r in rows if r['variant']==v)/1000,
  work_seconds=sum(r['work_ms'] for r in rows if r['variant']==v)/1000) for v in VARIANTS}
 (a.output/'summary.json').write_text(json.dumps(summary,indent=2));(a.output/'COMPLETE').touch()
 print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
