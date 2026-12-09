"""Keep outer diffusion, clause checks and candidate selection on the GPU."""
import tensorflow as tf
from .train_diffusionsat_official import randomized_rounding_tf


def make_compiled_sampler(model,steps):
    sparse=tf.SparseTensorSpec([None,None],tf.float32)
    ragged=tf.RaggedTensorSpec([None,None],tf.int32,row_splits_dtype=tf.int32)
    @tf.function(input_signature=[sparse,sparse,sparse,ragged])
    def run(adj_matrix,clauses_graph,variables_graph,solutions):
        n=tf.cast(adj_matrix.dense_shape[0]//2,tf.int32)
        x=tf.fill([n,2],.5)
        best=tf.cast(tf.sparse.reduce_sum(clauses_graph,axis=1),tf.int32)
        bits=tf.zeros([n],tf.bool)
        transposed=tf.sparse.transpose(adj_matrix)
        for k in tf.range(steps):
            t=1.-tf.cast(k,tf.float32)/float(steps)
            noisy=randomized_rounding_tf(x)
            output=model.diffusion_step(adj_matrix=adj_matrix,clauses_graph=clauses_graph,
                variables_graph=variables_graph,solutions=solutions,noise_scale=t,noisy_num=noisy)
            p=tf.sigmoid(output['prediction'])
            candidate=p>=.5
            literal_values=tf.cast(tf.concat([candidate,tf.logical_not(candidate)],axis=0),tf.float32)
            clause_support=tf.sparse.sparse_dense_matmul(transposed,literal_values[:,None])
            violated=tf.cast(clause_support<=0.,tf.float32)
            bad=tf.cast(tf.squeeze(tf.sparse.sparse_dense_matmul(clauses_graph,violated),axis=1),tf.int32)
            better=tf.logical_or(k==0,bad<best)
            replace=tf.squeeze(tf.sparse.sparse_dense_matmul(variables_graph,
                tf.cast(better[:,None],tf.float32),adjoint_a=True),axis=1)>0.
            bits=tf.where(replace,candidate,bits)
            best=tf.minimum(best,bad)
            t1=tf.sqrt(t);t2=tf.sqrt(tf.maximum(0.,t-1./float(steps)))
            predicted=tf.stack([1.-p,p],axis=1)
            alpha=(1.-t1)/(1.-t2)
            dist=predicted*(1.-t1)+t1/2.
            unnormalized=(noisy*alpha+(1.-alpha)/2.)*dist
            x=unnormalized/(tf.reduce_sum(unnormalized,axis=1,keepdims=True)+1e-8)
        # One final transfer: per-graph scores followed by a full assignment.
        return tf.concat([best,tf.cast(bits,tf.int32)],axis=0)
    return run
