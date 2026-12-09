"""Resident automatic CP-SAT worker with a bounded native solution-hint stage."""
from experiments.repro_paths import dependencies
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(dependencies() / 'solvers/ortools_py'))
import ortools
from ortools.sat.python import cp_model


def read(path):
    n=None;expected=None;clauses=[];pending=[]
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('c'):continue
        tokens=line.split()
        if tokens[0]=='p':n=int(tokens[2]);expected=int(tokens[3]);continue
        for token in tokens:
            lit=int(token)
            if lit:pending.append(lit)
            else:clauses.append(pending);pending=[]
    if pending or len(clauses)!=expected:raise ValueError('Invalid CNF')
    return n,clauses


def solve(fid,n,clauses,phases,mode,limit):
    start=time.perf_counter()
    model=cp_model.CpModel();x=[model.new_bool_var(f'x{i}') for i in range(n)]
    for clause in clauses:model.add_bool_or([x[l-1] if l>0 else ~x[-l-1] for l in clause])
    if mode=='model_hint':
        for var,phase in zip(x,phases):model.add_hint(var,int(phase>0))
    solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=1;solver.parameters.random_seed=0
    solver.parameters.max_time_in_seconds=limit
    solver.parameters.hint_conflict_limit=10
    solver.parameters.repair_hint=False
    solver.parameters.search_branching=cp_model.AUTOMATIC_SEARCH
    search=time.perf_counter();status=solver.solve(model);end=time.perf_counter()
    result='SAT' if status in (cp_model.OPTIMAL,cp_model.FEASIBLE) else 'UNSAT' if status==cp_model.INFEASIBLE else 'TIMEOUT'
    if status==cp_model.MODEL_INVALID:raise ValueError('Invalid CP-SAT model')
    if result=='SAT':
        values=[solver.value(v) for v in x]
        if not all(any((values[abs(l)-1]==1)==(l>0) for l in c) for c in clauses):
            raise ValueError('Invalid CP-SAT solution')
    response=solver.response_proto
    return dict(id=int(fid),engine='CP-SAT',variant=mode,status=result,
        work_ms=(end-start)*1000,search_ms=(end-search)*1000,nodes=None,decisions=None,
        branches=solver.num_branches,conflicts=solver.num_conflicts,
        backtracks=getattr(response,'num_backtracks',None),failures=None,
        advice_policy='bounded_native_hint_then_automatic' if mode=='model_hint' else 'automatic',
        ortools_version=ortools.__version__)


def main():
    solve(0,2,[[1,2]],[1,-1],'native',1.)
    print('READY',flush=True)
    for line in sys.stdin:
        if line.strip()=='QUIT':return
        fid,path,values,mode,_,seconds=line.rstrip('\n').split('\t')
        if mode not in ('native','model_hint'):raise ValueError('Unsupported CP-SAT advice mode')
        n,clauses=read(path);phases=list(map(int,values.split(',')))
        if len(phases)!=n:raise ValueError('Advice length')
        print(json.dumps(solve(fid,n,clauses,phases,mode,float(seconds))),flush=True)


if __name__=='__main__':main()
