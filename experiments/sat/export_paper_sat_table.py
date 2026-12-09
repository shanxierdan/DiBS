"""Export the completed official SAT report into the manuscript's paired table."""
import argparse, json
from pathlib import Path
def main():
 parser = argparse.ArgumentParser()
 parser.add_argument("run", type=Path)
 parser.add_argument("output", type=Path)
 args = parser.parse_args()
 data=json.loads((args.run/'solved_metrics.json').read_text());assert len(data['completed_rounds'])==24 and (args.run/'COMPLETE').exists()
 rs=data['aggregate'];labels={'CP':r'Choco~\citeyearpar{prudhomme2022choco}','LCG':r'Choco LCG~\citeyearpar{prudhomme2022choco}','Gecode':r'Gecode~\citeyearpar{schulte2026gecode}','JaCoP':r'JaCoP~\citeyearpar{kuchcinski2013jacop}','Glucose4.2.1':r'Glucose 4.2.1~\citeyearpar{audemard2009glucose}','MapleChrono':r'MapleChrono~\citeyearpar{nadel2018chronological}'}
 names={'CP':'Choco','LCG':'Choco LCG','Gecode':'Gecode','JaCoP':'JaCoP','Glucose4.2.1':'Glucose 4.2.1','MapleChrono':'MapleChrono'}
 lines=[r'% Generated from the completed 24-round formal SAT report.',r'\begin{table*}[t]',r'\centering',r'\caption{DiBS on SAT. Each solver is paired with its guided variant on 500 hard formulas. Statistics are averaged over 24 rounds.}',r'\label{tab:sat_transfer}',r'\small',r'\setlength{\tabcolsep}{2pt}',r'\renewcommand{\arraystretch}{1.08}',r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}cccccccccccc@{}}',r'\toprule',r'\multirow{3}{*}[-0.8ex]{\textbf{Solver}} & \multirow{3}{*}[-0.8ex]{\textbf{Solved}} & \multicolumn{7}{c}{\textbf{Commonly solved instances}} & \multicolumn{3}{c}{\textbf{Independently solved}} \\',r'\cmidrule(lr){3-9}\cmidrule(lr){10-12}',r'& & \multicolumn{3}{c}{\textbf{Nodes}} & \multicolumn{3}{c}{\textbf{Backtracks}} & \textbf{Time} & \textbf{Nodes} & \textbf{Backtracks} & \textbf{Time} \\',r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',r'& & \textbf{Mean} & \textbf{Med} & \textbf{p95} & \textbf{Mean} & \textbf{Med} & \textbf{p95} & \textbf{Mean} & \textbf{Mean} & \textbf{Mean} & \textbf{Mean} \\',r'\midrule']
 for engine in labels:
  own=[r for r in rs if r['engine']==engine and r['scope']=='own'];assert len(own)==2
  keys=('decisions','conflicts') if engine in ('Glucose4.2.1','MapleChrono') else ('nodes','backtracks')
  for idx,r in enumerate(own):
   c=next(x for x in rs if (x['engine'],x['mode'],x['scope'])==(engine,r['mode'],'common'))
   vals=[r['count']]+[c['metrics'][k][stat]/1000 for k in keys for stat in ('mean','median','p95')]+[c['metrics']['seconds']['mean']]+[r['metrics'][k]['mean']/(1 if k=='seconds' else 1000) for k in (*keys,'seconds')]
   nums=[f'{v:.2f}' for v in vals]
   solver=labels[engine] if idx==0 else r'\textbf{'+names[engine]+' + DiBS}'
   lines.append(solver+' & '+' & '.join(nums)+r' \\')
  if engine!='MapleChrono':lines.append(r'\midrule')
 lines += [r'\bottomrule',r'\end{tabular*}',r'\vspace{2pt}',r'\begin{minipage}{\textwidth}\footnotesize',r'Counts are in thousands; nodes and backtracks denote decisions and conflicts for Glucose and MapleChrono. Time is mean seconds per solved instance, including amortized model cost.',r'\end{minipage}',r'\end{table*}']
 args.output.parent.mkdir(parents=True, exist_ok=True);args.output.write_text('\n'.join(lines)+'\n');print(args.output)
if __name__=='__main__':main()
