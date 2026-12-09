"""Controlled CP/LCG guidance probe using the already generated assignments."""
from experiments.repro_paths import dependencies, java_tool
import argparse
from collections import defaultdict,Counter
import itertools
import json
from pathlib import Path
import random
import selectors
import sqlite3
import subprocess
import tempfile
import time
import zlib
from .corpus_dataset import SatCorpus

JAVA=str(java_tool('java'))
CLASSPATH=f"experiments/sat/solvers/choco_sat_classes:{dependencies() / 'choco/choco.jar'}"
MODES=['native','model_once','model_all','positive']


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--database',type=Path,required=True)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--timeout',type=float,default=2.)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--baseline-results',type=Path,
        help='Reuse completed native/local/random controls on the identical cohort')
    p.add_argument('--worker',choices=['choco','jacop','gecode','cpsat'],default='choco')
    p.add_argument('--jacop-jar',type=Path,default=Path('experiments/sat/solvers/jacop-4.10.0.jar'))
    p.add_argument('--modes',nargs='+',default=MODES,
        choices=MODES+['model_first','repair','frontier_repair','local_repair','random_repair','oracle',
                       'model_hint','negative_hint','random_hint'])
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.worker!='choco' and 'frontier_repair' in args.modes:
        raise ValueError('Variable-frontier adapter is currently Choco-only')
    labels={'jacop':'JaCoP','gecode':'Gecode','cpsat':'CP-SAT'}
    engines=[(False,'CP'),(True,'LCG')] if args.worker=='choco' else [(False,labels[args.worker])]
    predictions={r['id']:r for r in (json.loads(l) for l in args.predictions.open())}
    refs={}
    for line in args.reference.open():
        r=json.loads(line)
        if r.get('variant')=='native':refs[r['id']]=r
        elif 'native' in r:refs[r['id']]={'status':r['native']['status']}
    db=sqlite3.connect(f'file:{args.database}?mode=ro',uri=True)
    info={r[0]:r[1:] for r in db.execute('SELECT id,family,variables FROM formulas')}
    if args.manifest:
        chosen=json.loads(args.manifest.read_text())['formula_ids']
        if any(fid not in refs or fid not in predictions for fid in chosen):
            raise ValueError('Manifest not covered by reference/predictions')
    else:
        buckets=defaultdict(list)
        for fid,r in refs.items():
            buckets[(*info[fid],r['status'])].append(fid)
        chosen=[]
        rng=random.Random(20261112)
        for key in sorted(buckets):chosen.append(rng.choice(sorted(buckets[key])))
    (args.output/'manifest.json').write_text(json.dumps(dict(
        selection=('explicit design from manifest' if args.manifest else
                   'one seeded formula per family/size/native-status cell; independent of model outcome'),
        ids=chosen,timeout=args.timeout,modes=args.modes,
        explicit_manifest=str(args.manifest) if args.manifest else None,
        worker=args.worker,jacop_jar=str(args.jacop_jar) if args.worker=='jacop' else None),indent=2))
    oracle={}
    if 'oracle' in args.modes:
        with SatCorpus(args.database) as corpus:
            for fid in chosen:
                g=corpus.graph(fid)
                if g['label_status']=='SAT' and g['assignment'] is not None:
                    oracle[fid]=[1 if bit else -1 for bit in g['assignment']]
    error=(args.output/'java.stderr').open('w')
    if args.worker=='cpsat':
        import sys
        command=[sys.executable,'-m','experiments.sat.cpsat_sat_worker']
    elif args.worker=='gecode':
        command=['experiments/sat/solvers/gecode_sat_guidance']
    else:
        classpath=CLASSPATH if args.worker=='choco' else f"experiments/sat/solvers/sat_adapter_classes:{dependencies() / 'choco/choco.jar'}:{args.jacop_jar}"
        classname='ChocoSatGuidance' if args.worker=='choco' else 'JaCoPSatGuidance'
        command=[JAVA,'-Xms512m','-Xmx2g','-XX:+UseSerialGC','-XX:ActiveProcessorCount=1','-cp',classpath,classname]
    proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
        stderr=error,text=True,bufsize=1)
    def receive():
        ready=selectors.DefaultSelector();ready.register(proc.stdout,selectors.EVENT_READ)
        if not ready.select(max(60.,args.timeout*10)):
            proc.kill();raise TimeoutError('Resident Java solver did not respond')
        line=proc.stdout.readline().strip();ready.close()
        if not line:raise RuntimeError('Java solver exited; see java.stderr')
        return line
    if receive()!='READY':raise RuntimeError('Bad Java handshake')
    rows=[]
    with tempfile.TemporaryDirectory(prefix='dibs-choco-sat-') as temp:
        cnf=Path(temp)/'formula.cnf'
        def query(fid,phases,mode,lcg,timeout):
            solver_mode=mode
            if mode=='oracle':solver_mode='model_all'
            if mode=='local_repair':phases=[-1]*len(phases);solver_mode='repair'
            if mode=='random_repair':
                phases=random.Random(20261112+int(fid)).choices([-1,1],k=len(phases));solver_mode='repair'
            if mode=='negative_hint':phases=[-1]*len(phases);solver_mode='model_hint'
            if mode=='random_hint':
                phases=random.Random(20261112+int(fid)).choices([-1,1],k=len(phases));solver_mode='model_hint'
            proc.stdin.write('\t'.join([str(fid),str(cnf),','.join(map(str,phases)),solver_mode,
                                        str(lcg).lower(),str(timeout)])+'\n');proc.stdin.flush()
            return json.loads(receive())
        # Verify signed-clause encoding and both engines against brute force,
        # including contradictory units and an empty clause.
        rngtest=random.Random(12)
        formulas=[[[1],[-1]],[[1]],[[1,-2],[-1,2]],[[]]]
        for _ in range(8):
            formulas.append([[rngtest.choice([-1,1])*v for v in rngtest.sample(range(1,5),3)]
                             for _ in range(18)])
        for clauses in formulas:
            truth=any(all(any(bits[abs(l)-1]==(l>0) for l in c) for c in clauses)
                      for bits in itertools.product([False,True],repeat=4))
            cnf.write_text(f'p cnf 4 {len(clauses)}\n'+''.join(' '.join(map(str,c))+' 0\n' for c in clauses))
            for lcg,_ in engines:
                for mode in args.modes:
                    result=query(0,[1,-1,1,-1],mode,lcg,1.)
                    if result['status']!=('SAT' if truth else 'UNSAT'):
                        raise ValueError('Brute-force correctness check failed')
        print(f'All {len(formulas)*len(engines)*len(args.modes)} brute-force engine/phase checks passed',flush=True)
        completed=set()
        existing=args.output/'results.jsonl'
        if existing.exists():
            rows=[json.loads(l) for l in existing.open()]
            completed={(r['id'],r['engine'],r['variant']) for r in rows}
        elif args.baseline_results:
            allowed={'native','local_repair','random_repair','oracle'} & set(args.modes)
            rows=[json.loads(l) for l in args.baseline_results.open()]
            rows=[r for r in rows if r['id'] in chosen and r['variant'] in allowed]
            for r in rows:r['reused_from']=str(args.baseline_results)
            existing.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            completed={(r['id'],r['engine'],r['variant']) for r in rows}
        for offset,fid in enumerate(chosen):
            blob=db.execute('SELECT cnf_zlib FROM formulas WHERE id=?',(fid,)).fetchone()[0]
            cnf.write_bytes(zlib.decompress(blob))
            order=[(lcg,engine,mode) for lcg,engine in engines for mode in args.modes]
            rotation=offset%len(order);order=order[rotation:]+order[:rotation]
            for lcg,engine,mode in order:
                if (fid,engine,mode) in completed:continue
                if mode=='oracle' and fid not in oracle:continue
                phases=oracle[fid] if mode=='oracle' else predictions[fid]['phases']
                row=query(fid,phases,mode,lcg,args.timeout)
                if row['engine']!=engine:raise ValueError('Worker engine mismatch')
                row['variant']=mode
                row['diagnostic_only']=mode=='oracle'
                family,n=info[fid];row.update(family=family,variables=n,
                    native_cadical_status=refs[fid]['status'],
                    diffusion_solved=predictions[fid]['diffusion_solved'])
                if row['status'] in ('SAT','UNSAT') and refs[fid]['status'] in ('SAT','UNSAT'):
                    if row['status']!=refs[fid]['status']:raise ValueError('Status contradicts CaDiCaL')
                learned=mode.startswith('model') or mode in ['repair','frontier_repair']
                row['model_ms']=predictions[fid]['model_and_data_ms_share'] if learned else 0.
                row['total_ms']=row['work_ms']+row['model_ms']
                rows.append(row)
                with (args.output/'results.jsonl').open('a') as output:output.write(json.dumps(row)+'\n')
            print(f'{offset+1}/{len(chosen)} {fid} {family}-{n}',flush=True)
    proc.stdin.write('QUIT\n');proc.stdin.flush();proc.wait(timeout=10);error.close()
    summary={}
    for _,engine in engines:
        native={r['id']:r for r in rows if r['engine']==engine and r['variant']=='native'}
        for mode in args.modes:
            subset=[r for r in rows if r['engine']==engine and r['variant']==mode]
            common=[r for r in subset if r['status'] in ('SAT','UNSAT') and
                    native[r['id']]['status'] in ('SAT','UNSAT')]
            entry=dict(count=len(subset),statuses=dict(Counter(r['status'] for r in subset)),
                diagnostic_only=mode=='oracle',
                work_seconds=sum(r['work_ms'] for r in subset)/1000,
                total_seconds=sum(r['total_ms'] for r in subset)/1000,
                jointly_solved=len(common))
            baseline=[native[r['id']] for r in subset if r['id'] in native]
            entry['baseline_same_cases']=dict(count=len(baseline),
                statuses=dict(Counter(r['status'] for r in baseline)),
                work_seconds=sum(r['work_ms'] for r in baseline)/1000)
            for counter in ['nodes','decisions','backtracks','failures','branches','conflicts','propagations']:
                counted=[r for r in common if r.get(counter) is not None and native[r['id']].get(counter) is not None]
                base=sum(native[r['id']][counter] for r in counted)
                guided=sum(r[counter] for r in counted)
                entry[counter]=dict(native=base if counted else None,method=guided if counted else None,
                    counted=len(counted),reduction=1-guided/base if base else None)
            summary[engine+'/'+mode]=entry
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    (args.output/'COMPLETE').touch();print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
