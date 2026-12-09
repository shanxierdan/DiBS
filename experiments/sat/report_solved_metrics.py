"""Per-round solved cohorts: mean/median/P95, then mean across complete rounds."""
import argparse,json,statistics
from pathlib import Path
import numpy as np

METRICS=('nodes','backtracks','seconds','decisions','conflicts')
def stats(rows,pred,guided,key):
 if not rows:return None
 if key=='seconds':values=[(r['work_ms']+(pred[int(r['id'])]['model_and_data_ms_share'] if guided else 0))/1000 for r in rows]
 else:
  if any(r.get(key) is None for r in rows):return None
  values=[r[key] for r in rows]
 return dict(mean=statistics.mean(values),median=statistics.median(values),p95=float(np.percentile(values,95)))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);a=ap.parse_args()
 rounds=sorted(p for p in a.root.glob('round_*') if (p/'COMPLETE').exists());assert rounds
 protocol=json.loads((a.root/'protocol.json').read_text());methods=protocol['methods'];pairs=[]
 for i in range(0,len(methods),2):
  native,guided=methods[i:i+2];assert native[1]==guided[1] and native[2]=='native';pairs.append((native[1],guided[2]))
 observations=[]
 for folder in rounds:
  pred={r['id']:r for r in map(json.loads,(folder/'predictions.jsonl').read_text().splitlines())}
  for engine,mode in pairs:
   by_method={}
   for name in ('native',mode):
    path=folder/f'{engine}_{name}.jsonl';by_method[name]={int(r['id']):r for r in map(json.loads,path.read_text().splitlines())}
    assert set(by_method[name])==set(pred)
   solved={k:{fid for fid,r in rs.items() if r['status'] in ('SAT','UNSAT')} for k,rs in by_method.items()};joint=solved['native']&solved[mode]
   for scope in ('common','own'):
    for name in ('native',mode):
     ids=joint if scope=='common' else solved[name];rows=[by_method[name][fid] for fid in sorted(ids)]
     observations.append(dict(round=folder.name,engine=engine,scope=scope,mode=name,count=len(ids),metrics={key:stats(rows,pred,name!='native',key) for key in METRICS}))
 aggregate=[]
 for engine,mode in pairs:
  for scope in ('common','own'):
   for name in ('native',mode):
    rows=[r for r in observations if (r['engine'],r['scope'],r['mode'])==(engine,scope,name)]
    metrics={}
    for key in METRICS:
     if all(r['metrics'][key] is not None for r in rows):metrics[key]={stat:statistics.mean(r['metrics'][key][stat] for r in rows) for stat in ('mean','median','p95')}
     else:metrics[key]=None
    aggregate.append(dict(engine=engine,scope=scope,mode=name,rounds=len(rows),count=statistics.mean(r['count'] for r in rows),metrics=metrics))
 result=dict(completed_rounds=[p.name for p in rounds],aggregation='For each complete round, identify jointly solved and independently solved sets; calculate per-case mean/median/linear P95 in each cohort, then average each statistic across rounds. Counts are mean number solved per round.',time='Per-case worker work_ms (including preparation, construction and search) plus the prediction record model_and_data_ms_share for guided methods. Outer whole-cohort IPC/encoding residual cannot be assigned exactly to individual cases and is excluded. No timeout cases enter either solved cohort.',aggregate=aggregate,per_round=observations)
 (a.root/'solved_metrics.json').write_text(json.dumps(result,indent=2))
 def triple(r,key):
  v=r['metrics'][key];return '—' if v is None else ' / '.join(f'{v[s]:.2f}' for s in ('mean','median','p95'))
 lines=[f'Complete rounds: {len(rounds)}. Cells: mean / median / P95. Time in seconds, including per-case model cost. Each statistic is averaged across rounds.','']
 for scope in ('common','own'):
  lines.extend([scope,'','| Solver | Method | Cases/round | Nodes | Backtracks | Seconds/case |','|---|---|---:|---|---|---|'])
  for r in aggregate:
   if r['scope']==scope:lines.append(f"| {r['engine']} | {r['mode']} | {r['count']:.2f} | {triple(r,'nodes')} | {triple(r,'backtracks')} | {triple(r,'seconds')} |")
  lines.append('')
 lines.extend(['CDCL-native counters (distinct from nodes/backtracks)','','| Scope | Solver | Method | Decisions | Conflicts |','|---|---|---|---|---|'])
 for r in aggregate:
  if r['engine'] in ('Glucose4.2.1','MapleChrono'):lines.append(f"| {r['scope']} | {r['engine']} | {r['mode']} | {triple(r,'decisions')} | {triple(r,'conflicts')} |")
 (a.root/'solved_metrics.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
if __name__=='__main__':main()
