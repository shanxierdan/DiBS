"""Wait in a background shell for a GPU with no compute processes."""
import argparse
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--candidates',type=int,nargs='+',default=[0,1,2,3,4])
    p.add_argument('--interval',type=float,default=10.)
    p.add_argument('--stable-checks',type=int,default=3)
    args=p.parse_args();counts={i:0 for i in args.candidates};iteration=0
    while True:
        g=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
        names={int(a.strip()):b.strip() for a,b in (line.split(',') for line in g.splitlines())}
        used=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid',
                                         '--format=csv,noheader'],text=True).splitlines())
        for i in args.candidates:
            counts[i]=counts[i]+1 if names.get(i) not in used else 0
            if counts[i]>=args.stable_checks:print(i,flush=True);return
        if iteration%6==0:print('Waiting for an exclusively free GPU:',args.candidates,file=sys.stderr,flush=True)
        iteration+=1;time.sleep(args.interval)


if __name__=='__main__':main()
