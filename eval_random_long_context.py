"""Frozen random-DAG checkpoints: extend fixed-test contexts to 1200.

Keep original CPTs and RNG draws through context 500; generation batches stay
512 while GPU microbatches are smaller. Never fit or alter learned parameters.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from rebuttal_kl import ROOT, CONTEXTS, SEEDS, get_manifest
from data import get_graph_family, compile_template_from_structure, init_graph_params_uniform
from data.multigraph_sampler import sample_many_graphs
from utils.evaluate import _build_icl_x, _compute_parent_cfg, _cell_counts
from utils.kl_metrics import kl_divergence_safe
from utils.trainer import ICLLightningModule

OUT=ROOT/'random_long_context1200'
PREVIOUS_OUT=OUT
MAX_CONTEXT=1200
MIN_CONTEXT=500
NEW_CONTEXTS=[600,800,1000,1200]
ALL_CONTEXTS=list(CONTEXTS)+NEW_CONTEXTS
TASKS=[t for t in get_manifest()['tasks'] if t['model']['suite'] in ['random7','random10'] and t['model']['label'].endswith(', CE')]
assert len(TASKS)==12

def digest(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        h.update(name.encode());h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def load(t):
    assert torch.cuda.is_available(), 'GPU required for inference'
    lit=ICLLightningModule.load_from_checkpoint(t['checkpoint'],map_location='cpu')
    model=lit.model.to('cuda').eval()
    m=t['model']
    # Match train_random_dag.get_args and its checkpoint-evaluation fallback.
    # Older 7-node theory checkpoints omit mask_value from their metadata.
    mask_value=int(lit.hparams.get('mask_value',-1 if t['arch']=='theory' else 0))
    assert lit.hparams.loss_type=='ce'
    assert lit.hparams.n_layer==(2 if t['arch']=='theory' else 12)
    assert lit.hparams.n_head==(1 if t['arch']=='theory' else 8)
    rng=np.random.default_rng(18000+t['seed'])
    def test_input(length):
        rows=rng.integers(0,2,size=(4,length,m['nodes']),dtype=np.uint8)
        inp=_build_icl_x(rows,m['nodes']-1,mask_value)
        # The theory encoder requires binary data, not Gaussian test inputs.
        assert np.isin(inp[...,:m['nodes']],[-1,0,1]).all()
        assert np.all(inp[...,m['nodes']]==m['nodes']-1)
        return torch.as_tensor(inp,dtype=torch.float32,device='cuda')
    x=test_input(501)
    with torch.inference_mode():before=model(x).cpu().numpy()
    initial=digest(model)
    buffers=[]
    if t['arch']=='gpt2':
        # Existing forward clamps position IDs. This is exact because all wpe
        # entries are zero and frozen, not learned positional extrapolation.
        assert not model.gpt2.wpe.weight.requires_grad
        assert torch.count_nonzero(model.gpt2.wpe.weight).item()==0
        for i,block in enumerate(model.gpt2.h):
            b=block.attn.bias
            if b.shape[-1]<MAX_CONTEXT+1:
                size=b.shape[-1]
                extended=torch.tril(torch.ones(MAX_CONTEXT+1,MAX_CONTEXT+1,dtype=b.dtype,device=b.device)).view(1,1,MAX_CONTEXT+1,MAX_CONTEXT+1)
                assert torch.equal(extended[:,:,:size,:size],b), 'Unexpected attention mask; do not change semantics'
                block.attn.bias=extended
                buffers.append(i)
    with torch.inference_mode():
        after=model(x).cpu().numpy()
        np.testing.assert_allclose(after,before,rtol=0,atol=1e-6)
        long=model(test_input(MAX_CONTEXT+1))
        assert torch.isfinite(long).all()
        split=torch.cat([model(x[:2]),model(x[2:])]).cpu().numpy()
        np.testing.assert_allclose(split,after,rtol=0,atol=2e-5)
    assert digest(model)==initial
    info=dict(checkpoint=t['checkpoint'],seed=t['seed'],suite=m['suite'],arch=t['arch'],
              layers=int(lit.hparams.n_layer),heads=int(lit.hparams.n_head),trained_max_seq_len=lit.hparams.get('max_seq_len'),
              mask_value=mask_value,mask_source='checkpoint' if 'mask_value' in lit.hparams else 'train_random_dag architecture default',parameter_sha256=initial,
              enlarged_attention_buffers=buffers,commit=os.environ['GIT_COMMIT'],torch_version=torch.__version__,
              device=torch.cuda.get_device_name(),attention_backend=model.gpt2.config._attn_implementation if t['arch']=='gpt2' else 'theory',
              contexts=[c for c in [500]+NEW_CONTEXTS if c>=MIN_CONTEXT],episodes=5000,sampling_batch=512,inference_batch=16,
              baseline_floor=.01,model_floor=1e-6,test_family='fixed Tree/Chain/General',retraining=False)
    print('PASS compatibility '+json.dumps(info),flush=True)
    return model,info

def smoke():
    results=[]
    for t in TASKS:
        if t['seed']!=1111:continue
        model,info=load(t);results.append(info)
        del model;torch.cuda.empty_cache()
    (OUT/'smoke_pass.json').write_text(json.dumps(results,indent=2))
    print(f'PASS all four model configurations support {MAX_CONTEXT} contexts',flush=True)

def run(index):
    assert (OUT/'smoke_pass.json').exists()
    task=TASKS[index];m=task['model'];seed=task['seed']
    if MIN_CONTEXT>500:
        previous=json.loads((PREVIOUS_OUT/'tasks'/str(index)/'complete.json').read_text())
    dest=OUT/'tasks'/str(index);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():
        print('Already complete',index);return
    model,info=load(task)
    if MIN_CONTEXT>500:
        for key in ['parameter_sha256','mask_value','checkpoint']:
            assert info[key]==previous[key],key
        info['previous_results']=str(PREVIOUS_OUT/'tasks'/str(index))
    (dest/'provenance.json').write_text(json.dumps(info,indent=2))
    graphs,names=get_graph_family(m['family'],m['nodes'],seed=seed+5000)
    prng=np.random.default_rng(seed+2000)
    for graph,name in zip(graphs,names):
        tpl=compile_template_from_structure(graph)
        params=init_graph_params_uniform(tpl,num_graphs=5000,seed=int(prng.integers(0,1000000)))
        rng=np.random.default_rng(123)
        if (dest/f'{name}_complete.json').exists():continue
        old=pd.read_csv(Path(task['destination'])/'fixed_structures'/f'eval_tv_{name}.csv').set_index(['context_len','target_index'])
        final_old=pd.read_csv(ROOT/'final_reply_clip001/baselines'/f"{m['suite']}_{seed}"/'metrics.csv').query('graph == @name').set_index(['context_len','target_index'])
        records=[];first=True;start_time=time.monotonic()
        partial=dest/f'{name}_predictions.csv.gz.partial'
        with gzip.open(partial,'wt',compresslevel=3) as raw:
            for context in ALL_CONTEXTS:
                sums={k:np.zeros(m['nodes']) for k in ['kl_model','kl_naive','kl_bayes','tv_model','tv_naive','tv_bayes','legacy_kl_naive','legacy_kl_bayes']}
                for start in range(0,5000,512):
                    b=min(512,5000-start)
                    ids=rng.integers(0,5000,size=b,dtype=np.int64)
                    x=sample_many_graphs(template=tpl,p1_list=params,graph_ids=ids,num_examples=context+1,rng=rng)
                    if context<MIN_CONTEXT:continue
                    for node in range(m['nodes']):
                        cfg=_compute_parent_cfg(x[:,-1,:],tpl.parent_idx[node])
                        p=params[node][ids,cfg].astype(np.float64)
                        inp=_build_icl_x(x,node,info['mask_value'])
                        predictions=[]
                        for offset in range(0,b,16):
                            with torch.inference_mode():
                                q=torch.sigmoid(model(torch.as_tensor(inp[offset:offset+16],dtype=torch.float32,device='cuda'))).cpu().numpy().reshape(-1)
                            predictions.append(q)
                        q=np.concatenate(predictions).astype(np.float64)
                        assert np.isfinite(q).all()
                        frame=dict(context_len=np.full(b,context),target_index=np.full(b,node),episode=np.arange(start,start+b),cpt_id=ids,p_true=p,y_test=x[:,-1,node],parents_cfg=cfg,p_hat_model=q)
                        metrics=dict(kl_model=kl_divergence_safe(p,q),tv_model=np.abs(p-q))
                        for method,parents in [('naive',np.arange(node)),('bayes',tpl.parent_idx[node])]:
                            n1,n=_cell_counts(x[:,:-1,:],parents,node)
                            c=_compute_parent_cfg(x[:,-1,:],parents)
                            one,total=n1[np.arange(b),c],n[np.arange(b),c]
                            q=np.divide(one,total,out=np.full(b,np.nan),where=total>0)
                            frame[f'p_hat_{method}']=q;frame[f'count_{method}']=total;frame[f'ones_{method}']=one
                            metrics[f'kl_{method}']=kl_divergence_safe(p,q,eps=.01)
                            metrics[f'legacy_kl_{method}']=kl_divergence_safe(p,q)
                            metrics[f'tv_{method}']=np.where(total>0,np.abs(p-q),1.)
                        for k,v in metrics.items():sums[k][node]+=v.sum()
                        pd.DataFrame(frame).to_csv(raw,index=False,header=first);first=False
                if context<MIN_CONTEXT:continue
                for node in range(m['nodes']):
                    row=dict(graph=name,context_len=context,target_index=node,num_episodes=5000,**{k:v[node]/5000 for k,v in sums.items()})
                    if context==500:
                        for method in ['model','naive','bayes']:
                            key='kl_model' if method=='model' else f'legacy_kl_{method}'
                            np.testing.assert_allclose(row[key],old.loc[(500,node),f'kl_{method}'],rtol=0,atol=2e-5 if method=='model' else 1e-10)
                        for method in ['naive','bayes']:
                            np.testing.assert_allclose(row[f'kl_{method}'],final_old.loc[(500,node),f'kl_{method}'],rtol=0,atol=1e-10)
                    records.append(row)
                print(f'PASS task={index} graph={name} context={context} elapsed={time.monotonic()-start_time:.0f}s',flush=True)
        partial.replace(dest/f'{name}_predictions.csv.gz')
        pd.DataFrame(records).to_csv(dest/f'{name}_metrics.csv',index=False)
        (dest/f'{name}_complete.json').write_text(json.dumps(info))
    assert digest(model)==info['parameter_sha256']
    (dest/'complete.json').write_text(json.dumps(info,indent=2))
    print('PASS task complete',index,flush=True)

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frames=[]
    for i,t in enumerate(TASKS):
        dest=OUT/'tasks'/str(i);assert (dest/'complete.json').exists(),i
        for graph in ['tree','chain','general']:
            frames.append(pd.read_csv(dest/f'{graph}_metrics.csv').assign(suite=t['model']['suite'],model=t['arch'],seed=t['seed']))
    data=pd.concat(frames,ignore_index=True);data.to_csv(OUT/'results.csv',index=False)
    if MIN_CONTEXT>500:
        assert set(data.context_len)=={c for c in NEW_CONTEXTS if c>=MIN_CONTEXT}
        data=pd.concat([pd.read_csv(PREVIOUS_OUT/'results.csv'),data],ignore_index=True)
        assert not data.duplicated(['suite','model','seed','graph','context_len','target_index']).any()
        data.to_csv(OUT/'results.csv',index=False)
    plt.rcParams.update({'font.size':14})
    for suite in ['random7','random10']:
        fig,axes=plt.subplots(1,3,figsize=(17,5),sharey=True)
        for ax,graph in zip(axes,['chain','tree','general']):
            d=data[(data.suite==suite)&(data.graph==graph)]
            for arch,col,label in [('gpt2','C7','GPT-2 (12L8H)'),('theory','C0','Theory (2L1H)')]:
                v=d[d.model==arch].groupby(['context_len','seed']).kl_model.mean().unstack('seed')
                ax.errorbar(v.index,v.mean(axis=1),yerr=v.std(axis=1),color=col,marker='D',capsize=3,label=label)
            for method,col,label in [('naive','C1','Naive'),('bayes','C2','Bayes (true parents)')]:
                v=d[d.model=='gpt2'].groupby(['context_len','seed'])[f'kl_{method}'].mean().unstack('seed')
                paired=d[d.model=='theory'].groupby(['context_len','seed'])[f'kl_{method}'].mean().unstack('seed')
                np.testing.assert_allclose(v,paired,rtol=0,atol=1e-12)
                ax.errorbar(v.index,v.mean(axis=1),yerr=v.std(axis=1),color=col,marker='o',capsize=3,label=label)
            ax.set_title(graph.title());ax.set_xlabel('Number of Examples');ax.grid(alpha=.3)
        axes[0].set_ylabel('KL Divergence')
        fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,fontsize=12)
        fig.suptitle(f'Random-DAG training ({7 if suite=="random7" else 10} nodes): frozen checkpoints')
        fig.tight_layout(rect=(0,.12,1,.92))
        for ext in ['png','pdf']:fig.savefig(OUT/f'{suite}_500_{MAX_CONTEXT}.{ext}',dpi=200,bbox_inches='tight')
        plt.close(fig)
    (OUT/'report_complete.json').write_text(json.dumps(dict(commit=os.environ['GIT_COMMIT'],tasks=len(TASKS))))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['smoke','run','report']);parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--max-context',type=int,choices=[1200,1400,1800,2000],default=1200)
    args=parser.parse_args()
    MAX_CONTEXT=args.max_context
    if MAX_CONTEXT==1400:
        MIN_CONTEXT=1400
        NEW_CONTEXTS=NEW_CONTEXTS+[1400]
        ALL_CONTEXTS=list(CONTEXTS)+NEW_CONTEXTS
        OUT=ROOT/'random_long_context1400'
    elif MAX_CONTEXT==1800:
        PREVIOUS_OUT=ROOT/'random_long_context1400'
        MIN_CONTEXT=1600
        NEW_CONTEXTS=NEW_CONTEXTS+[1400,1600,1800]
        ALL_CONTEXTS=list(CONTEXTS)+NEW_CONTEXTS
        OUT=ROOT/'random_long_context1800'
    elif MAX_CONTEXT==2000:
        PREVIOUS_OUT=ROOT/'random_long_context1800'
        MIN_CONTEXT=2000
        NEW_CONTEXTS=NEW_CONTEXTS+[1400,1600,1800,2000]
        ALL_CONTEXTS=list(CONTEXTS)+NEW_CONTEXTS
        OUT=ROOT/'random_long_context2000'
    OUT.mkdir(parents=True,exist_ok=True)
    run(args.index) if args.mode=='run' else globals()[args.mode]()
