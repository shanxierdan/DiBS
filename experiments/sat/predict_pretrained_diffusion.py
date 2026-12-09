"""Generate coherent phase assignments using the full pretrained diffusion sampler."""
import argparse
from collections import defaultdict,deque
import json
from pathlib import Path
import time
import numpy as np
from .train_diffusionsat_official import tf,QuerySAT,AdaBeliefOptimizer,tensors,sample
from .corpus_dataset import SatCorpus
from .train_diffusionsat_official import violations
from .compiled_diffusion_sampler import make_compiled_sampler


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--database',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--checkpoint-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--inner-rounds',type=int,default=32)
    p.add_argument('--max-nodes',type=int,default=20000)
    p.add_argument('--seed',type=int,default=20261111)
    p.add_argument('--split',choices=['test','validation','train'],default='test')
    p.add_argument('--backend',choices=['reference','compiled'],default='reference')
    args=p.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    gpus=tf.config.list_physical_devices('GPU')
    if not gpus:raise RuntimeError('TensorFlow GPU required')
    for gpu in gpus:tf.config.experimental.set_memory_growth(gpu,True)
    tf.random.set_seed(args.seed)
    ids=json.loads(args.manifest.read_text())['formula_ids']
    corpus=SatCorpus(args.database)
    metadata={r[0]:r[1:] for r in corpus.connection.execute(
        'SELECT id,variables,clauses,family,split FROM formulas')}
    if any(metadata[i][-1]!=args.split for i in ids):raise ValueError('Manifest split mismatch')
    def graph(fid):
        g=corpus.graph(fid)
        g['assignment']=[0]*g['variables']
        return g
    model=QuerySAT(AdaBeliefOptimizer(),feature_maps=args.width,query_maps=args.width,
                   train_rounds=args.inner_rounds,test_rounds=args.inner_rounds)
    g=graph(ids[0]);b=tensors([g])
    model(b['adj_matrix'],variables_graph=b['variables_graph'],
          clauses_graph=b['clauses_graph'],labels=b['solutions'].flat_values,training=False)
    source=tf.train.latest_checkpoint(str(args.checkpoint_dir))
    if not source:raise FileNotFoundError(args.checkpoint_dir)
    tf.train.Checkpoint(model=model).restore(source).assert_existing_objects_matched().expect_partial()
    compiled=make_compiled_sampler(model,args.steps) if args.backend=='compiled' else None
    def generate(graphs):
        if compiled is None:return sample(model,graphs,args.steps,return_assignments=True)
        packed=compiled(**tensors(graphs)).numpy()
        bad=packed[:len(graphs)];assignment=packed[len(graphs):].astype(bool)
        _,actual=violations(graphs,assignment)
        if not np.array_equal(bad,actual):raise ValueError('Compiled candidate score mismatch')
        return bad==0,bad,assignment
    generate([g])  # uncharged model, graph and kernel warmup
    records=[]
    phases_ms=dict(data=0.,diffusion_and_pack=0.,export=0.)
    batches=0
    def consume(batch_ids):
        nonlocal batches
        began=time.perf_counter()
        graphs=[graph(fid) for fid in batch_ids]
        loaded=time.perf_counter()
        solved,bad,assignment=generate(graphs)
        inferred=time.perf_counter()
        offset=0
        for i,(fid,g) in enumerate(zip(batch_ids,graphs)):
            n=g['variables'];bits=assignment[offset:offset+n]
            records.append(dict(id=fid,phases=np.where(bits,1,-1).tolist(),
                diffusion_solved=bool(solved[i]),violated_clauses=int(bad[i]),
                clauses=g['clauses']))
            offset+=n
        phases_ms['data']+=(loaded-began)*1000
        phases_ms['diffusion_and_pack']+=(inferred-loaded)*1000
        phases_ms['export']+=(time.perf_counter()-inferred)*1000
        batches+=1
        print('predicted',len(records),'of',len(ids),flush=True)
    start=time.perf_counter()
    batch,nodes=[],0
    for fid in ids:
        nv,nc,_,_=metadata[fid];size=2*nv+nc
        if batch and nodes+size>args.max_nodes:
            consume(batch);batch,nodes=[],0
        batch.append(fid);nodes+=size
    if batch:consume(batch)
    elapsed=(time.perf_counter()-start)*1000
    for r in records:r['model_and_data_ms_share']=elapsed/len(records)
    # Interleave all family/size cells; do not let the first partial report
    # consist exclusively of the largest 3SAT cell.
    groups=defaultdict(deque)
    for r in records:
        nv,_,family,_=metadata[r['id']];groups[(family,nv)].append(r)
    ordered=[]
    while any(groups.values()):
        for key in sorted(groups):
            if groups[key]:ordered.append(groups[key].popleft())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(''.join(json.dumps(r)+'\n' for r in ordered))
    by_group={}
    for fid in ids:
        nv,_,family,_=metadata[fid]
        key=f'{family}-{nv}'
        if key not in by_group:by_group[key]=dict(count=0,solved=0)
        by_group[key]['count']+=1
    for r in ordered:
        nv,_,family,_=metadata[r['id']]
        by_group[f'{family}-{nv}']['solved']+=int(r['diffusion_solved'])
    summary=dict(count=len(records),checkpoint=source,diffusion_steps=args.steps,split=args.split,
        inner_rounds=args.inner_rounds,width=args.width,model_and_data_total_ms=elapsed,
        backend=args.backend,max_nodes=args.max_nodes,batches=batches,phases_ms=phases_ms,
        full_solutions=sum(r['diffusion_solved'] for r in records),by_group=by_group)
    args.output.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
