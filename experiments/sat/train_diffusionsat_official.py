"""Train the unchanged official TensorFlow QuerySAT on audited DiBS SAT data.

This adapter changes data loading, logging and checkpoint paths only. The
denoiser, corruption, per-round objective and AdaBelief come from the pinned
official checkout. Sampling follows that checkout's baseline reverse update.
"""
from __future__ import annotations
import argparse
from collections import OrderedDict
import json
import os
from pathlib import Path
import random
import sqlite3
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = ROOT / 'experiments/sat/third_party/DiffusionSAT'
sys.path.insert(0, str(OFFICIAL))
import tensorflow as tf
from model.query_sat import QuerySAT, randomized_rounding_tf
from optimization.AdaBelief import AdaBeliefOptimizer
from experiments.sat.corpus_dataset import SatCorpus


class AuditedData:
    def __init__(self, database, manifest):
        self.corpus = SatCorpus(database)
        self.ids = json.loads(Path(manifest).read_text())
        if not self.ids:
            raise ValueError(f'No audited examples in {manifest}')
        selected = set(self.ids)
        self.metadata = {r[0]: r[1:] for r in self.corpus.connection.execute(
            'SELECT id,variables,clauses FROM formulas') if r[0] in selected}
        self.cache = OrderedDict()

    def get(self, fid):
        if fid not in self.cache:
            self.cache[fid] = self.corpus.graph(fid)
            if len(self.cache) > 512:
                self.cache.popitem(last=False)
        self.cache.move_to_end(fid)
        return self.cache[fid]

    def random_batch(self, seed, max_nodes):
        rng = random.Random(seed)
        selected, nodes = [], 0
        while True:
            fid = rng.choice(self.ids)
            nvars, nclauses = self.metadata[fid]
            size = 2*nvars+nclauses
            if selected and nodes+size > max_nodes:
                break
            selected.append(fid)
            nodes += size
            if nodes >= max_nodes:
                break
        return [self.get(fid) for fid in selected]


def tensors(graphs):
    nv = sum(g['variables'] for g in graphs)
    nc = sum(g['clauses'] for g in graphs)
    edge, vg, cg, assignments = [], [], [], []
    vo = co = 0
    for i, graph in enumerate(graphs):
        n = graph['variables']
        edge.extend((vo+int(l)%n+(nv if l >= n else 0), co+int(c))
                    for l, c in zip(graph['literal_nodes'], graph['clause_nodes']))
        vg.extend((i, vo+j) for j in range(n))
        cg.extend((i, co+j) for j in range(graph['clauses']))
        assignments.append(graph['assignment'])
        vo += n
        co += graph['clauses']
    def sparse(indices, shape):
        return tf.sparse.reorder(tf.SparseTensor(
            np.asarray(indices, dtype=np.int64),
            np.ones(len(indices), dtype=np.float32), shape))
    return dict(adj_matrix=sparse(edge, [2*nv, nc]),
                variables_graph=sparse(vg, [len(graphs), nv]),
                clauses_graph=sparse(cg, [len(graphs), nc]),
                solutions=tf.ragged.constant(assignments, dtype=tf.int32,
                                              row_splits_dtype=tf.int32))


def violations(graphs, assignment):
    result, counts, offset = [], [], 0
    for graph in graphs:
        n = graph['variables']
        values = assignment[offset:offset+n]
        literals = np.asarray(graph['literal_nodes'])
        clause = np.asarray(graph['clause_nodes'])
        true = values[literals % n] == (literals < n)
        hits = np.zeros(graph['clauses'], dtype=np.int32)
        np.add.at(hits, clause, true)
        counts.append(int(np.count_nonzero(hits == 0)))
        result.append(counts[-1] == 0)
        offset += n
    return np.asarray(result), np.asarray(counts)


def sample(model, graphs, steps, return_assignments=False):
    inputs = tensors(graphs)
    n = sum(g['variables'] for g in graphs)
    x = tf.fill([n, 2], .5)
    ever = np.zeros(len(graphs), dtype=bool)
    best = np.array([g['clauses'] for g in graphs])
    best_assignment = np.zeros(n,dtype=bool) if return_assignments else None
    for k in range(steps):
        t = 1.-k/steps
        noisy = randomized_rounding_tf(x)
        # Official sampler's use_baseline_sampling=True starts from this sample.
        output = model.diffusion_step(**inputs, noise_scale=tf.constant(t, tf.float32),
                                      noisy_num=noisy)
        p = tf.sigmoid(output['prediction'])
        assignment = p.numpy() >= .5
        solved, bad = violations(graphs, assignment)
        if return_assignments:
            offset = 0
            for i,g in enumerate(graphs):
                stop = offset+g['variables']
                if k == 0 or bad[i] < best[i]:
                    best_assignment[offset:stop] = assignment[offset:stop]
                offset = stop
        ever |= solved
        best = np.minimum(best, bad)
        # Reproduce reverse_distribution_step_theoretic from the official code.
        # It uses sqrt(t), not sqrt(t-dt), in this factor; record that code/paper
        # distinction rather than silently substituting a different sampler.
        t1, t2 = np.sqrt(t), np.sqrt(max(0., t-1./steps))
        predicted = tf.stack([1.-p, p], axis=1)
        alpha = (1.-t1)/(1.-t2)
        next_dist = predicted*(1.-t1)+t1/2.
        unnormalized = (noisy*alpha+(1.-alpha)/2.)*next_dist
        x = unnormalized/(tf.reduce_sum(unnormalized, axis=1, keepdims=True)+1e-8)
    if return_assignments:
        # Verify that each retained full assignment has the recorded score.
        _, actual_bad = violations(graphs,best_assignment)
        if not np.array_equal(actual_bad,best):
            raise ValueError('Retained diffusion assignment/score mismatch')
        return ever, best, best_assignment
    return ever, best


def evaluate(model, dataset, limit, seed, steps, batch_nodes):
    chosen = random.Random(seed).sample(dataset.ids, min(limit, len(dataset.ids)))
    solved, bads, clauses, losses = [], [], [], []
    pending, nodes = [], 0
    started = time.monotonic()
    def consume(graphs):
        inputs = tensors(graphs)
        # Loss validation legitimately uses target assignments; sample() above
        # calls diffusion_step(), whose official implementation uses labels=None.
        # No ground-truth assignment enters the sampling or candidate selection.
        _, loss, _ = model.call(inputs['adj_matrix'],
            clauses_graph=inputs['clauses_graph'], variables_graph=inputs['variables_graph'],
            training=False, labels=inputs['solutions'].flat_values,
            noise_scale=tf.constant(.5, tf.float32))
        losses.append((float(loss), len(graphs)))
        ok, bad = sample(model, graphs, steps)
        solved.extend(ok.tolist())
        bads.extend(bad.tolist())
        clauses.extend(g['clauses'] for g in graphs)
    for fid in chosen:
        g = dataset.get(fid)
        size = 2*g['variables']+g['clauses']
        if pending and nodes+size > batch_nodes:
            consume(pending)
            pending, nodes = [], 0
        pending.append(g)
        nodes += size
    if pending:
        consume(pending)
    return dict(instances=len(solved), diffusion_steps=steps,
                solved=sum(solved), solve_rate=float(np.mean(solved)),
                best_violated_clause_fraction=float(sum(bads)/sum(clauses)),
                validation_loss=sum(a*n for a,n in losses)/sum(n for _,n in losses),
                seconds=time.monotonic()-started)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--database', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=167000)
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--rounds', type=int, default=32)
    p.add_argument('--max-nodes', type=int, default=20000)
    p.add_argument('--validate-every', type=int, default=1000)
    p.add_argument('--validation-limit', type=int, default=128)
    p.add_argument('--validation-manifest', type=Path)
    p.add_argument('--diffusion-steps', type=int, default=32)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--seed', type=int, default=20261110)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if not (args.audit/'COMPLETE').exists():
        raise ValueError('Full data audit must pass before training')
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        raise RuntimeError('No TensorFlow GPU available; refusing slow CPU training')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)
    train = AuditedData(args.database, args.audit/'train_ids.json')
    val = AuditedData(args.database, args.validation_manifest or args.audit/'validation_ids.json')
    cohort = args.validation_manifest.stem if args.validation_manifest else 'small_3sat'
    schedule = tf.keras.optimizers.schedules.CosineDecay(.001, args.steps, alpha=.5)
    optimizer = AdaBeliefOptimizer(learning_rate=schedule, beta_1=.9, beta_2=.999,
                                   epsilon=1e-8, clip_gradients=True)
    model = QuerySAT(optimizer, feature_maps=args.width, query_maps=args.width,
                     train_rounds=args.rounds, test_rounds=args.rounds)
    step = tf.Variable(0, dtype=tf.int64, trainable=False)
    ckpt = tf.train.Checkpoint(model=model, optimizer=optimizer, step=step)
    args.output.mkdir(parents=True, exist_ok=True)
    manager = tf.train.CheckpointManager(ckpt, str(args.output/'checkpoints'), 3)
    best_manager = tf.train.CheckpointManager(
        ckpt, str(args.output/('best_'+cohort if args.validation_manifest else 'best')), 1)
    inputs = tensors([train.get(train.ids[0])])
    model(inputs['adj_matrix'], clauses_graph=inputs['clauses_graph'],
               variables_graph=inputs['variables_graph'], training=False,
               labels=inputs['solutions'].flat_values)
    if manager.latest_checkpoint:
        ckpt.restore(manager.latest_checkpoint).assert_existing_objects_matched()
    config = vars(args).copy()
    config = {k:str(v) if isinstance(v, Path) else v for k,v in config.items()}
    config.update(parameters=model.count_params(), training_instances=len(train.ids),
                  validation_instances=len(val.ids), tensorflow=tf.__version__,
                  visible_gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
                  official_commit='2258e4873c2be38732463edaf93a6c43fb89ac6f')
    (args.output/'config.json').write_text(json.dumps(config, indent=2))
    print(json.dumps(dict(event='start', step=int(step.numpy()), **config)), flush=True)
    metrics_path = args.output/'metrics.jsonl'
    best_score = -1.
    if metrics_path.exists():
        for line in metrics_path.read_text().splitlines():
            record = json.loads(line)
            if record.get('event') == 'validation' and record.get('validation_cohort', 'small_3sat') == cohort:
                best_score = max(best_score, record['solve_rate'])
    def record(row):
        if row.get('event') == 'validation':
            row['validation_cohort'] = cohort
        print(json.dumps(row), flush=True)
        with metrics_path.open('a') as handle:
            handle.write(json.dumps(row)+'\n')
    if best_score < 0. and args.steps > 2:
        metrics = evaluate(model, val, args.validation_limit, args.seed,
                           args.diffusion_steps, args.max_nodes)
        record(dict(event='validation', step=int(step.numpy()), **metrics))
    started, seen, accumulated = time.monotonic(), 0, 0.
    for iteration in range(int(step.numpy())+1, args.steps+1):
        graphs = train.random_batch(args.seed+iteration, args.max_nodes)
        result = model.train_step(**tensors(graphs))
        value = float(result['loss'])
        if not np.isfinite(value):
            raise FloatingPointError(f'Nonfinite training loss at step {iteration}')
        if iteration == int(step.numpy())+1 and iteration == 1:
            finite = all(g is None or bool(tf.reduce_all(tf.math.is_finite(
                g.values if isinstance(g, tf.IndexedSlices) else g)))
                         for g in result['gradients'])
            if not finite:
                raise FloatingPointError('Nonfinite gradients')
        step.assign(iteration)
        seen += 1
        accumulated += value
        if iteration % args.log_every == 0 or iteration == 1:
            elapsed = time.monotonic()-started
            record(dict(event='train', step=iteration, loss=accumulated/seen,
                        seconds_per_step=elapsed/seen, batch_graphs=len(graphs)))
            started, seen, accumulated = time.monotonic(), 0, 0.
        if iteration % args.validate_every == 0 or iteration == args.steps:
            manager.save(checkpoint_number=iteration)
            metrics = evaluate(model, val, args.validation_limit, args.seed,
                               args.diffusion_steps, args.max_nodes)
            record(dict(event='validation', step=iteration, **metrics))
            if metrics['solve_rate'] > best_score:
                best_score = metrics['solve_rate']
                best_manager.save(checkpoint_number=iteration)
            started, seen, accumulated = time.monotonic(), 0, 0.
    (args.output/'COMPLETE').touch()


if __name__ == '__main__':
    main()
