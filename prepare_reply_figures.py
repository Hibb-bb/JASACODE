"""Final baseline-projected KL figures; style adapted from Dennis 5109ef1.

Baseline-only CPU replay preserves the original sampling stream. Transformer
KL is read unchanged from frozen evaluations (numerical epsilon 1e-6).
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rebuttal_kl import ROOT, CONTEXTS, SEEDS, get_manifest
from data import get_graph_family, compile_template_from_structure, init_graph_params_uniform, structure_title
from data.multigraph_sampler import sample_many_graphs
from utils.evaluate import _cell_counts, _compute_parent_cfg
from utils.kl_metrics import kl_divergence_safe
from check_projection import tasks as projection_tasks

OUT = ROOT / 'final_reply_clip001'
SUITES = ['mixed7', 'disjoint7', 'nested7', 'random7', 'random10']
METHODS = ['naive', 'bayes', 'union_bayes']
LABELS = {'model':'Transformer', 'naive':'Naive', 'bayes':'Bayes (true parents)', 'union_bayes':'Bayes (union parents)'}
COLORS = {'model':'C0', 'naive':'C1', 'bayes':'C2', 'union_bayes':'C3'}
TITLE = {'mixed7':'Mixed tree / chain / general (7 nodes)', 'disjoint7':'Disjoint graphs (7 nodes)', 'nested7':'Nested graphs (7 nodes)', 'random7':'Random-DAG training (7 nodes)', 'random10':'Random-DAG training (10 nodes)'}
MODELS = [m for m in get_manifest()['models'] if m['label'].endswith(', CE') and '4L' not in m['label']]
JOBS = [(s, seed) for s in SUITES for seed in (SEEDS if s.startswith('random') else [1111])]

def saved(m, seed, graph):
    return pd.read_csv(Path(m['destination']) / f"{m['prefix']}_seed{seed}_{m['suffix']}_eval/fixed_structures/eval_tv_{graph}.csv")

def replay(index):
    suite, seed = JOBS[index]
    m = next(m for m in MODELS if m['suite']==suite)
    dest = OUT / 'baselines' / f'{suite}_{seed}'
    dest.mkdir(parents=True, exist_ok=True)
    graphs, names = get_graph_family(m['family'], m['nodes'], seed=seed+5000 if m['random'] else 42)
    templates = [compile_template_from_structure(g) for g in graphs]
    union = [np.arange(t) if m['random'] else np.unique(np.concatenate([g.parent_idx[t] for g in templates])) for t in range(m['nodes'])]
    prng = np.random.default_rng(seed+2000 if m['random'] else 9999)
    records = []
    for i, (tpl, name) in enumerate(zip(templates, names)):
        params = init_graph_params_uniform(tpl, num_graphs=5000, seed=int(prng.integers(0, 1000000)))
        rng = np.random.default_rng(123 if m['random'] else 123+i*1000)
        old = saved(m, seed, name).groupby(['context_len','target_index']).mean(numeric_only=True)
        partial = dest / f'{name}_predictions.csv.gz.partial'
        first = True
        with gzip.open(partial, 'wt', compresslevel=3) as raw:
            for context in CONTEXTS:
                sums = np.zeros((m['nodes'], 3, 2))
                for start in range(0, 5000, 512):
                    b = min(512, 5000-start)
                    ids = rng.integers(0, 5000, size=b, dtype=np.int64)
                    x = sample_many_graphs(template=tpl, p1_list=params, graph_ids=ids, num_examples=context+1, rng=rng)
                    for t in range(m['nodes']):
                        p = params[t][ids, _compute_parent_cfg(x[:,-1,:],tpl.parent_idx[t])]
                        frame = dict(context_len=np.full(b,context), target_index=np.full(b,t), episode=np.arange(start,start+b), p_true=p)
                        for j, (method, parents) in enumerate(zip(METHODS, [np.arange(t),tpl.parent_idx[t],union[t]])):
                            n1,n = _cell_counts(x[:,:-1,:],parents,t)
                            cfg = _compute_parent_cfg(x[:,-1,:],parents)
                            one,total = n1[np.arange(b),cfg],n[np.arange(b),cfg]
                            q = np.divide(one,total,out=np.full(b,np.nan),where=total>0)
                            sums[t,j] += [kl_divergence_safe(p,q,eps=.01).sum(),kl_divergence_safe(p,q).sum()]
                            frame[f'p_hat_{method}']=q
                            frame[f'n1_{method}']=one
                            frame[f'n_{method}']=total
                        pd.DataFrame(frame).to_csv(raw,index=False,header=first)
                        first=False
                for t in range(m['nodes']):
                    row=dict(graph=name,context_len=context,target_index=t)
                    for j,method in enumerate(METHODS):
                        np.testing.assert_allclose(sums[t,j,1]/5000,old.loc[(context,t),f'kl_{method}'],rtol=0,atol=1e-10)
                        row[f'kl_{method}']=sums[t,j,0]/5000
                    records.append(row)
                print(f'PASS {suite} {seed} {name} context={context}',flush=True)
        partial.replace(dest / f'{name}_predictions.csv.gz')
    metrics=pd.DataFrame(records)
    task_index=next(i for i,t in enumerate(projection_tasks()) if t['model']['suite']==suite and t['seed']==seed)
    previous=pd.read_csv(ROOT/'projection_diagnostic'/'tasks'/f'{task_index}.csv')
    for method in METHODS:
        expected=previous[(previous.method==method)&(previous.floor==.01)].set_index(['graph','context_len','target_index']).kl
        actual=metrics.set_index(['graph','context_len','target_index']).loc[expected.index,f'kl_{method}']
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-10)
    metrics.to_csv(dest/'metrics.csv',index=False)
    (dest/'complete.json').write_text(json.dumps(dict(commit=os.environ['GIT_COMMIT'],suite=suite,seed=seed,floor=.01)))

def curve(ax, data, col, label, color, marker='o', alpha=1):
    v=data.groupby(['context_len','seed'])[col].mean().unstack('seed')
    ax.errorbar(v.index,v.mean(axis=1),yerr=v.std(axis=1),marker=marker,color=color,label=label,alpha=alpha,capsize=3)

def block(axes, data, random):
    for ax,method,title in zip([axes[0,0],axes[0,1],axes[1,0]],['model','bayes','naive'],['Transformer','Bayesian Inference','Naive Inference']):
        for t,g in data.groupby('target_index'):
            curve(ax,g,'kl_'+method,f'Node {t}',f'C{t}',alpha=.7)
        ax.set_title(title)
    axes[0,0].legend(fontsize=14,loc='upper right')
    for method in ['model','naive','bayes']+([] if random else ['union_bayes']):
        curve(axes[1,1],data,'kl_'+method,'Bayes' if random and method=='bayes' else LABELS[method],COLORS[method])
    axes[1,1].set_title('Averaged Across Nodes')
    axes[1,1].legend(fontsize=12,loc='upper right')
    for ax,lab in zip(axes.flat,['(a)','(b)','(c)','(d)']):
        ax.grid(alpha=.3)
        ax.text(.02,.98,lab,transform=ax.transAxes,fontsize=20,fontweight='bold',va='top')
    for ax in axes[:,0]: ax.set_ylabel('KL Divergence')
    for ax in axes[1,:]: ax.set_xlabel('Number of Examples')

def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf']: fig.savefig(path.with_suffix('.'+ext),dpi=200,bbox_inches='tight')
    plt.close(fig)

def report():
    plt.rcParams.update({'font.size':20,'axes.titlesize':20,'axes.labelsize':20,'xtick.labelsize':16,'ytick.labelsize':16,'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans']})
    all_data=[]
    for suite in SUITES:
        models=sorted([m for m in MODELS if m['suite']==suite],key=lambda m:'Theory' in m['label'])
        names=get_graph_family(models[0]['family'],models[0]['nodes'],seed=42)[1]
        groups={}
        for m in models:
            tag='theory2L' if 'Theory' in m['label'] else 'original'
            for graph in names:
                frames=[]
                for seed in SEEDS:
                    dest=OUT/'baselines'/f"{suite}_{seed if m['random'] else 1111}"
                    assert (dest/'complete.json').exists(), dest
                    base=pd.read_csv(dest/'metrics.csv').query('graph == @graph')
                    model=saved(m,seed,graph).groupby(['context_len','target_index'],as_index=False).kl_model.mean()
                    joined=model.merge(base,on=['context_len','target_index'],validate='one_to_one')
                    assert len(joined)==len(CONTEXTS)*m['nodes']
                    frames.append(joined.assign(seed=seed))
                groups[tag,graph]=pd.concat(frames)
                all_data.append(groups[tag,graph].assign(suite=suite,model=tag))
        for zoom in [False,True]:
            suffix='zoom300' if zoom else 'full'
            fig=plt.figure(figsize=(21,25),layout='constrained')
            fig.get_layout_engine().set(w_pad=.02,h_pad=.02,wspace=0,hspace=0)
            sub=fig.subfigures(3,3,width_ratios=[.05,1,1],hspace=.025,wspace=0)
            for r,graph in enumerate(names):
                sub[r,0].text(.5,.5,structure_title(graph),rotation=90,ha='center',va='center',fontsize=28,fontweight='bold')
                for c,tag in enumerate(['original','theory2L']):
                    d=groups[tag,graph]
                    if zoom: d=d[d.context_len>=300]
                    sf=sub[r,c+1]
                    axes=sf.subplots(2,2,sharex=True,sharey=True)
                    block(axes,d,suite.startswith('random'))
                    if r==0: sf.suptitle('Original construction' if c==0 else 'Theory construction (2L/1H)',fontsize=26,fontweight='bold')
                    single,aa=plt.subplots(2,2,figsize=(12,10),sharex=True,sharey=True,layout='constrained')
                    block(aa,d,suite.startswith('random'))
                    single.suptitle(TITLE[suite]+' — '+structure_title(graph)+'\n'+('Original construction' if c==0 else 'Theory construction (2L/1H)'),fontsize=22)
                    save(single,OUT/suite/f'{tag}_{graph}_{suffix}')
            fig.suptitle(TITLE[suite],fontsize=30)
            save(fig,OUT/suite/f'grid_{suffix}')
            fig,axes=plt.subplots(1,3,figsize=(19,6),layout='constrained')
            for ax,graph in zip(axes,names):
                for tag,color,label in [('original','C7','Original construction'),('theory2L','C0','Theory construction (2L/1H)')]:
                    d=groups[tag,graph]
                    if zoom:d=d[d.context_len>=300]
                    curve(ax,d,'kl_model',label,color,'D')
                for method in METHODS:
                    if suite.startswith('random') and method=='union_bayes':continue
                    curve(ax,d,'kl_'+method,'Bayes' if suite.startswith('random') and method=='bayes' else LABELS[method],COLORS[method])
                ax.set_title(structure_title(graph));ax.set_xlabel('Number of Examples');ax.grid(alpha=.3)
            axes[0].set_ylabel('KL Divergence')
            handles,labels=axes[0].get_legend_handles_labels()
            fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=14)
            fig.suptitle(TITLE[suite])
            save(fig,OUT/suite/f'comparison_{suffix}')
    pd.concat(all_data).to_csv(OUT/'plotted_data.csv',index=False)
    (OUT/'complete.json').write_text(json.dumps(dict(commit=os.environ['GIT_COMMIT'],baseline_floor=.01,transformer_epsilon=1e-6,style_source='origin/rebuttal-and-lcjepa@5109ef1',seeds=SEEDS)))
    print('PASS all final figures saved',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['replay','report']);p.add_argument('--index',type=int,default=0)
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    replay(a.index) if a.mode=='replay' else report()
