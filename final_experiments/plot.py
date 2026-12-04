"""Regenerate final paper and response-letter grids from a portable CSV."""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .settings import SUITES, SEEDS, CONTEXTS, LONG_CONTEXTS, PROJECT
from .plotting import block, curve, save, COLORS, LABELS
from plot_paper_random_dag import main as paper_grid

def validate(data):
    keys = ['suite', 'model', 'seed', 'graph', 'context_len', 'target_index']
    if data.duplicated(keys).any(): raise ValueError('Duplicate plotting rows')
    if set(data.suite) != set(SUITES): raise ValueError('Expected all four final suites')
    for suite, (nodes, _) in SUITES.items():
        graphs = ['lag1','lag2','lag3'] if suite=='disjoint7' else ['chain','tree','general']
        contexts = LONG_CONTEXTS if suite.startswith('random') else CONTEXTS
        for model in ['theory2L','original']:
            for graph in graphs:
                for seed in SEEDS:
                    d=data[(data.suite==suite)&(data.model==model)&(data.graph==graph)&(data.seed==seed)]
                    if len(d)!=nodes*len(contexts) or set(d.context_len)!=set(contexts) or set(d.target_index)!=set(range(nodes)):
                        raise ValueError(f'Incomplete data: {suite}/{model}/{graph}/{seed}')
                    cols=['kl_model','kl_naive','kl_bayes']+([] if suite.startswith('random') else ['kl_union_bayes'])
                    if not np.isfinite(d[cols]).all().all() or (d[cols]<-1e-12).any().any():
                        raise ValueError(f'Invalid KL values: {suite}/{model}/{graph}/{seed}')

def response_grid(data, suite, zoom, output):
    random=suite.startswith('random'); lo=500 if random else 300; hi=2000 if random else 500
    graphs=['lag1','lag2','lag3'] if suite=='disjoint7' else ['chain','tree','general']
    fig=plt.figure(figsize=(21,25),layout='constrained')
    fig.get_layout_engine().set(w_pad=.02,h_pad=.02,wspace=0,hspace=0)
    sub=fig.subfigures(3,3,width_ratios=[.05,1,1],hspace=.025,wspace=0)
    for r, graph in enumerate(graphs):
        sub[r,0].text(.5,.5,graph.title() if not graph.startswith('lag') else 'Lag-'+graph[-1],
                      rotation=90,ha='center',va='center',fontsize=24,fontweight='bold')
        for c, model in enumerate(['original','theory2L']):
            d=data[(data.suite==suite)&(data.graph==graph)&(data.model==model)]
            if zoom: d=d[d.context_len.between(lo,hi)]
            sf=sub[r,c+1]; axes=sf.subplots(2,2,sharex=True,sharey=False)
            block(axes,d,random)
            pernode=[axes[0,0],axes[0,1],axes[1,0]]
            limits=(min(a.get_ylim()[0] for a in pernode),max(a.get_ylim()[1] for a in pernode))
            for a in pernode: a.set_ylim(*limits)
            top=.08 if suite=='random10' else .04
            avg=axes[1,1]; avg.set_ylim(-.002 if top==.08 else -.001,top) if zoom else avg.set_ylim(0,.8)
            avg.set_yticks(np.linspace(0,top,5) if zoom else np.arange(0,.81,.2))
            if not zoom:
                inset=avg.inset_axes([.35,.23,.61,.36]); detail=d[d.context_len.between(lo,hi)]
                for method in ['model','naive','bayes']+([] if random else ['union_bayes']):
                    curve(inset,detail,'kl_'+method,LABELS[method],COLORS[method])
                pad=(hi-lo)*.04; inset.set_xlim(lo-pad,hi+pad); inset.set_ylim(-.002 if top==.08 else -.001,top)
                inset.set_xticks([500,1200,2000] if random else [300,400,500]); inset.set_yticks([0,top/2,top])
                inset.tick_params(labelsize=11,pad=1); inset.grid(alpha=.25)
                inset.set_title(f'{lo}–{hi} examples',fontsize=12,pad=3)
                avg.indicate_inset_zoom(inset,edgecolor='crimson',linestyle='--',alpha=.65)
            if c==1:
                for a in axes[:,0]: a.set_ylabel(' ')
            if r==0: sf.suptitle('GPT-2 (12L8H)' if c==0 else 'Theory (2L1H)',fontsize=24,fontweight='bold')
    suffix=f'zoom{lo}_{hi}' if zoom else 'full'
    save(fig,output/f'{suite}_kl_clip001_grid_{suffix}')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=PROJECT/'final_experiments/results/plotted_data.csv')
    p.add_argument('--output',type=Path,default=PROJECT/'outputs/final_figures')
    p.add_argument('--kind',choices=['paper','response','all'],default='all')
    p.add_argument('--validate-only',action='store_true')
    a=p.parse_args(); data=pd.read_csv(a.source); validate(data)
    if a.validate_only: print('PASS: all 24 model/seed runs and all context/node cells'); return
    if a.kind in ('paper','all'):
        for model in ['theory2L','original']:
            for family in ['random','small']: paper_grid(family,model,a.source,a.output)
    if a.kind in ('response','all'):
        plt.rcParams.update({'font.size':20,'axes.titlesize':20,'axes.labelsize':20,'xtick.labelsize':16,'ytick.labelsize':16})
        for suite in SUITES:
            for zoom in [True,False]: response_grid(data,suite,zoom,a.output)
    print(f'Figures saved to {a.output}')

if __name__=='__main__': main()
