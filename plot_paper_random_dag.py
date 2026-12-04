"""Paper grids for one architecture: random DAGs and small graph families."""
import argparse
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from final_experiments.plotting import block, curve, save, COLORS, LABELS
import hashlib

PROJECT=Path(__file__).resolve().parent
OUT=PROJECT/'rebuttal_second_round/paper_random_dag'
SOURCE=PROJECT/'rebuttal_second_round/response_grid_package/plotted_data.csv'

def main(kind='random',model='theory2L',source=SOURCE,output=None):
    out=Path(output) if output else (OUT if model=='theory2L' else PROJECT/'rebuttal_second_round/paper_gpt2_appendix')
    out.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(source)
    random=kind=='random'
    suites=['random7','random10'] if random else ['mixed7','disjoint7']
    data=data[(data.model==model)&data.suite.isin(suites)]
    expected={1,2,5,10,20,50,100,200,300,400,500}
    if random:expected.update([600,800,1000,1200,1400,1600,1800,2000])
    assert set(data.context_len)==expected
    plt.rcParams.update({'font.size':20,'axes.titlesize':20,'axes.labelsize':20,'xtick.labelsize':16,'ytick.labelsize':16,
                         'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans']})
    fig=plt.figure(figsize=(21,25),layout='constrained')
    fig.get_layout_engine().set(w_pad=.02,h_pad=.02,wspace=0,hspace=0)
    sub=fig.subfigures(3,3,width_ratios=[.05,1,1],hspace=.025,wspace=0)
    for r,graph in enumerate(['chain','tree','general']):
        if random:sub[r,0].text(.5,.5,graph.title(),rotation=90,ha='center',va='center',fontsize=24,fontweight='bold')
        for c,suite in enumerate(suites):
            nodes=10 if suite=='random10' else 7
            graph_name=f'lag{r+1}' if suite=='disjoint7' else graph
            d=data[(data.suite==suite)&(data.graph==graph_name)]
            assert d.seed.nunique()==3 and len(d)==len(expected)*nodes*3
            sf=sub[r,c+1];axes=sf.subplots(2,2,sharex=True,sharey=False)
            block(axes,d,random)
            pernode=[axes[0,0],axes[0,1],axes[1,0]]
            lower=min(a.get_ylim()[0] for a in pernode);upper=max(a.get_ylim()[1] for a in pernode)
            for a in pernode:a.set_ylim(lower,upper)
            avg=axes[1,1];avg.set_ylim(0,.8);avg.set_yticks(np.arange(0,.81,.2))
            inset=avg.inset_axes([.35,.23,.61,.36])
            detail=d[d.context_len>=(500 if random else 300)]
            for method in ['model','naive','bayes']+([] if random else ['union_bayes']):
                curve(inset,detail,'kl_'+method,'Bayes' if random and method=='bayes' else LABELS[method],COLORS[method])
            inset.set_xlim(*( (440,2060) if random else (292,508) ));inset.set_ylim(-.001 if nodes==7 else -.002,.04 if nodes==7 else .08)
            inset.set_xticks([500,1200,2000] if random else [300,400,500]);inset.set_yticks([0,.02,.04] if nodes==7 else [0,.04,.08])
            inset.tick_params(labelsize=11,pad=1);inset.grid(alpha=.25)
            inset.set_title('500–2000 examples' if random else '300–500 examples',fontsize=12,pad=3)
            avg.indicate_inset_zoom(inset,edgecolor='crimson',linestyle='--',alpha=.65)
            if c==1:
                for a in axes[:,0]:a.set_ylabel(' ')
            if random and r==0:sf.suptitle(f'{nodes} nodes',fontsize=24,fontweight='bold')
            elif not random:sf.suptitle(f'Mixed: {graph.title()}' if c==0 else f'Disjoint: Lag-{r+1}',fontsize=24,fontweight='bold')
    architecture='theory' if model=='theory2L' else 'gpt2'
    name=('random_dag_' if random else 'mixed_disjoint_')+architecture+'_grid_full'
    save(fig,out/name)
    (out/(name+'_provenance.json')).write_text(json.dumps(dict(commit=os.environ.get('GIT_COMMIT','not supplied'),source=str(source),source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),model=model,seeds=[1111,2222,3333],baseline_floor=.01,model_floor=1e-6),indent=2))
    print('PASS: '+name,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['theory2L','original'],default='theory2L')
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    main(model=args.model,source=args.source,output=args.output)
    main('small',model=args.model,source=args.source,output=args.output)
