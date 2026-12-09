"""Balanced full-cohort SAT timing; checkpoints and policies frozen on validation."""
from experiments.repro_paths import dependencies
import argparse, hashlib, json, os, selectors, sqlite3, subprocess, sys, time, zlib
from pathlib import Path
from .probe_choco_sat import JAVA, CLASSPATH

METHODS=[(w,e,m) for w,e,g in [('choco','CP','repair'),('choco','LCG','repair'),
 ('gecode','Gecode','repair'),('jacop','JaCoP','repair'),('cpsat','CP-SAT','model_hint')]
 for m in ('native',g)]

def worker(w, err):
 if w=='cpsat_native_phase':cmd=['experiments/sat/solvers/cpsat_native_phase']
 elif w in ('cpsat_v4','g42','maplechrono'):cmd=[sys.executable,'-m','experiments.sat.phase_native_worker','--backend',w]
 elif w=='choco':cmd=[JAVA,'-Xms512m','-Xmx2g','-XX:+UseSerialGC','-XX:ActiveProcessorCount=1','-cp',CLASSPATH,'ChocoSatGuidance']
 elif w=='jacop':cmd=[JAVA,'-Xms512m','-Xmx2g','-XX:+UseSerialGC','-XX:ActiveProcessorCount=1','-cp',f"experiments/sat/solvers/sat_adapter_classes:{dependencies() / 'choco/choco.jar'}:experiments/sat/solvers/jacop-4.10.0.jar",'JaCoPSatGuidance']
 elif w=='gecode':cmd=['experiments/sat/solvers/gecode_sat_guidance']
 else:cmd=[sys.executable,'-m','experiments.sat.cpsat_sat_worker']
 p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1)
 return p

def receive(p,timeout):
 with selectors.DefaultSelector() as s:
  s.register(p.stdout,selectors.EVENT_READ)
  if not s.select(timeout):p.kill();raise TimeoutError('Worker response timeout')
 line=p.stdout.readline().strip()
 if not line:raise RuntimeError('Worker exited')
 return line

def main():
 a=argparse.ArgumentParser();a.add_argument('--output',type=Path,required=True);a.add_argument('--rounds',type=int,default=140)
 a.add_argument('--timeout',type=float,default=10);a.add_argument('--gpu',type=int,required=True)
 a.add_argument('--checkpoint-dir',type=Path,default=Path('experiments/sat/results/diffusionsat_repro_20261110/artifacts/pretrain_best'))
 a.add_argument('--steps',type=int,default=8);a.add_argument('--width',type=int,default=128)
 a.add_argument('--inner-rounds',type=int,default=32)
 a.add_argument('--policy-file',type=Path,help='Frozen native/guided adapter list, selected on validation')
 a.add_argument('--manifest',type=Path,default=Path('experiments/sat/data/cadical_v2/hard_test_500.json'))
 a.add_argument('--database',type=Path,required=True,help='SQLite containing the frozen test formulas')
 a.add_argument('--round-start',type=int,default=0);a.add_argument('--round-stop',type=int)
 a=a.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 methods=METHODS
 if a.policy_file:
  policy_document=json.loads(a.policy_file.read_text());policies=policy_document['methods']
  methods=[(p['worker'],p['engine'],mode) for p in policies for mode in ('native',p['guided'])]
  if len({p['engine'] for p in policies})!=len(policies):raise ValueError('Duplicate backend pair')
  for key in ('steps','width','inner_rounds'):
   if key in policy_document:assert getattr(a,key)==policy_document[key],f'Frozen {key} changed'
  if policy_document.get('pysat_library'):
   expected=Path(policy_document['pysat_library']).resolve()
   actual=Path(os.environ.get('DIBS_PYSAT_PATH','experiments/sat/solvers/pysat_py')).resolve()
   assert actual==expected,'Frozen PySAT library mismatch'
  if policy_document.get('cpsat_route_policy'):
   route_path=a.output/'cpsat_route_policy.json';route=policy_document['cpsat_route_policy']
   if route_path.exists() and json.loads(route_path.read_text())!=route:raise ValueError('Frozen route changed')
   route_path.write_text(json.dumps(route,indent=2));os.environ['DIBS_CP_ROUTE_FILE']=str(route_path.resolve())
 adapter_paths=[Path(__file__),*[Path('experiments/sat')/n for n in
  ('phase_native_worker.py','research_guidance_v4.py','research_pysat_backends.py','research_cpsat_guidance.py',
   'cpsat_sat_worker.py','predict_pretrained_diffusion.py','compiled_diffusion_sampler.py','train_diffusionsat_official.py','corpus_dataset.py')]]
 if any(w=='cpsat_native_phase' for w,_,_ in methods):
  adapter_paths.extend(Path('experiments/sat')/n for n in ('solvers/cpsat_native_phase','CpSatNativePhaseWorker.cpp','prepare_cpsat_native_bridge.py','third_party/ortools915_native/sdk/lib/libortools.so.9.15.6755'))
 if os.environ.get('DIBS_PYSAT_PATH'):
  lib=Path(os.environ['DIBS_PYSAT_PATH'])
  adapter_paths.extend([*lib.glob('pysolvers*.so'),lib/'pysat/solvers.py'])
 for directory in ('experiments/sat/solvers/choco_sat_classes','experiments/sat/solvers/sat_adapter_classes'):
  adapter_paths.extend(sorted(Path(directory).rglob('*.class')))
 adapter_paths.extend(Path(p) for p in ('experiments/sat/solvers/gecode_sat_guidance','experiments/sat/solvers/jacop-4.10.0.jar',str(dependencies() / 'choco/choco.jar')))
 adapter_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in adapter_paths}
 def check_adapters():
  for name,sha in adapter_hashes.items():
   if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=sha:raise ValueError(f'Adapter source changed during frozen test: {name}')
 db=a.database;manifest=a.manifest
 checkpoint=a.checkpoint_dir
 checkpoint_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
  for p in sorted(checkpoint.iterdir()) if p.is_file()}
 ids=json.loads(manifest.read_text())['formula_ids'];assert ids and len(set(ids))==len(ids)
 if a.policy_file:assert len(ids)==policy_document['formula_count']
 connection=sqlite3.connect(f'file:{db}?mode=ro',uri=True)
 inputs=a.output/'inputs';inputs.mkdir(exist_ok=True);truth={}
 for fid in ids:
  split,raw,blob=connection.execute('SELECT split,label_raw,cnf_zlib FROM formulas WHERE id=?',(fid,)).fetchone()
  assert split=='test';truth[fid]=raw;path=inputs/f'{fid}.cnf'
  if not path.exists():path.write_bytes(zlib.decompress(blob))
 protocol=dict(rounds=a.rounds,formula_count=len(ids),timeout_seconds=a.timeout,methods=methods,
  ordering=f'{len(methods)} cyclic rotations followed by their reversals',
  policy_sha256=hashlib.sha256(a.policy_file.read_bytes()).hexdigest() if a.policy_file else None,
  adapter_sha256=adapter_hashes,
  cpu_affinity=sorted(os.sched_getaffinity(0)),gpu=a.gpu,steps=a.steps,width=a.width,
  pysat_library=os.environ.get('DIBS_PYSAT_PATH'),
  inner_rounds=a.inner_rounds,max_nodes=60000,backend='compiled',checkpoint_files=checkpoint_files,
  manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),checkpoint=str(checkpoint),
  timing='resident warmed worker; complete-cohort wall time including request encoding/IPC/CNF parsing/model construction/search/result parsing; guided methods additionally charged fresh per-round generation incl data/packing/transfer/export; startup/warmup excluded',
  timeout_reporting=f'all {len(ids)} cases included; report solved/statuses and PAR2, never discard timeouts',
  seed='20261112 + round index; same generated advice for all guided backends in a round')
 protocol=json.loads(json.dumps(protocol))
 protocol_path=a.output/'protocol.json'
 if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:
  raise ValueError('Resume protocol/checkpoint changed; use a separate output directory')
 protocol_path.write_text(json.dumps(protocol,indent=2))
 for r in range(a.round_start,min(a.round_stop or a.rounds,a.rounds)):
  folder=a.output/f'round_{r+1:03}';folder.mkdir(exist_ok=True)
  if (folder/'COMPLETE').exists():continue
  check_adapters()
  subprocess.run([sys.executable,'-m','experiments.sat.wait_free_gpu','--candidates',str(a.gpu),'--stable-checks','2'],check=True)
  pred=folder/'predictions.jsonl'
  # Incomplete generation is never resumed as if complete.
  if not pred.with_suffix('.summary.json').exists():
   cmd=[os.environ.get('DIBS_TF_PYTHON', sys.executable),'-m','experiments.sat.predict_pretrained_diffusion',
    '--database',str(db),'--manifest',str(manifest),'--checkpoint-dir',str(checkpoint),'--output',str(pred),
    '--steps',str(a.steps),'--width',str(a.width),'--inner-rounds',str(a.inner_rounds),
    '--max-nodes','60000','--backend','compiled','--seed',str(20261112+r)]
   with (folder/'generation.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
  predictions={x['id']:x for x in map(json.loads,pred.read_text().splitlines())};assert set(predictions)==set(ids)
  generation_ms=sum(x['model_and_data_ms_share'] for x in predictions.values())
  shift=r%len(methods);order=methods[shift:]+methods[:shift]
  if (r//len(methods))%2:order=list(reversed(order))
  for w,e,m in order:
   check_adapters()
   name=f'{e}_{m}';report=folder/f'{name}.json'
   if report.exists():continue
   with (folder/f'{name}.stderr').open('w') as err:
    p=worker(w,err)
    try:
     assert receive(p,120)=='READY'
     # Same full-cohort ordering, and one real-input warmup for every method.
     def query(fid,mode):
      phases=predictions[fid]['phases'] if mode!='native' else [-1]*len(predictions[fid]['phases'])
      p.stdin.write('\t'.join([str(fid),str(inputs/f'{fid}.cnf'),','.join(map(str,phases)),mode,str(e=='LCG').lower(),str(a.timeout)])+'\n');p.stdin.flush()
      return json.loads(receive(p,max(120,a.timeout*10)))
     query(ids[0],m)
     rows=[];checkpoint_ms=0.;began=time.perf_counter()
     for offset,fid in enumerate(ids,1):
      row=query(fid,m)
      if row['engine']!=e:raise ValueError('Engine mismatch')
      if row['status'] not in ('SAT','UNSAT','TIMEOUT'):raise ValueError(row)
      rows.append(row)
      if offset%100==0 or offset==len(ids):
       saved=time.perf_counter()
       (folder/f'{name}.partial.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
       (folder/'progress.json').write_text(json.dumps(dict(round=r+1,engine=e,mode=m,processed=offset,
        total=len(ids),solved=sum(x['status'] in ('SAT','UNSAT') for x in rows),
        elapsed_seconds=time.perf_counter()-began),indent=2))
       print(f'PROGRESS round={r+1} method={name} cases={offset}/{len(ids)}',flush=True)
       checkpoint_ms+=(time.perf_counter()-saved)*1000
     search_ms=(time.perf_counter()-began)*1000-checkpoint_ms
     # Persist outside timed block; workers independently verify all SAT assignments.
     (folder/f'{name}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
     statuses={s:sum(x['status']==s for x in rows) for s in ('SAT','UNSAT','TIMEOUT')}
     record=dict(round=r+1,worker=w,engine=e,mode=m,count=len(rows),statuses=statuses,
      cohort_wall_ms=search_ms,generation_ms=generation_ms if m!='native' else 0,
      total_ms=search_ms+(generation_ms if m!='native' else 0),
      par2_ms=sum(2*a.timeout*1000 if x['status']=='TIMEOUT' else x['work_ms'] for x in rows)+(generation_ms if m!='native' else 0),
      counters={k:sum(x[k] for x in rows) if all(x.get(k) is not None for x in rows) else None
       for k in ('nodes','backtracks','decisions','branches','conflicts','failures')})
     report.write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
    finally:
     if p.poll() is None:
      p.stdin.write('QUIT\n');p.stdin.flush();p.wait(timeout=20)
   # Check solved SAT/UNSAT agreement across methods as each finishes.
   known={}
   for path in folder.glob('*_*.jsonl'):
    if path.name.endswith('.partial.jsonl'):continue
    for row in map(json.loads,path.read_text().splitlines()):
     if row['status'] not in ('SAT','UNSAT'):continue
     fid=int(row['id'])
     if fid in known and known[fid]!=row['status']:raise ValueError(f'Contradictory statuses: {fid}')
     known[fid]=row['status']
  (folder/'COMPLETE').touch()
 if all((a.output/f'round_{r+1:03}'/'COMPLETE').exists() for r in range(a.rounds)):(a.output/'COMPLETE').touch()
if __name__=='__main__':main()
