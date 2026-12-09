"""Resident interface for refined CP-SAT and two unmodified CDCL backbones."""
import argparse,json,sys
from .cpsat_sat_worker import read
from .research_guidance_v4 import solve_cp,solve_sat,CP_MODES,CP_EXTRA,SAT_MODES,SAT_EXTRA
LABELS={'cpsat_v4':'CP-SAT','g42':'Glucose4.2.1','maplechrono':'MapleChrono'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--backend',choices=LABELS,required=True);a=p.parse_args()
 def run(fid,n,clauses,phases,mode,limit):
  if a.backend=='cpsat_v4':
   if mode not in CP_MODES+CP_EXTRA:raise ValueError(mode)
   r=solve_cp(fid,n,clauses,phases,mode,limit)
  else:
   if mode not in SAT_MODES+SAT_EXTRA:raise ValueError(mode)
   r=solve_sat(a.backend,fid,n,clauses,phases,mode,limit)
  r['engine']=LABELS[a.backend];return r
 assert run(0,2,[[1,2],[-1,2]],[1,-1],'native',1)['status']=='SAT'
 print('READY',flush=True)
 for line in sys.stdin:
  if line.strip()=='QUIT':return
  fid,path,values,mode,_,limit=line.rstrip('\n').split('\t');n,clauses=read(path);phases=list(map(int,values.split(',')))
  if len(phases)!=n:raise ValueError('Phase vector mismatch')
  print(json.dumps(run(int(fid),n,clauses,phases,mode,float(limit))),flush=True)
if __name__=='__main__':main()
