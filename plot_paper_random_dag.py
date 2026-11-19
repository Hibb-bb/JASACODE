"""Paper figure: theory-only random-DAG models, 7 versus 10 nodes."""
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prepare_reply_figures import block, curve, save, COLORS, LABELS

PROJECT=Path(__file__).resolve().parent
OUT=PROJECT/'rebuttal_second_round/paper_random_dag'
SOURCE=PROJECT/'rebuttal_second_round/response_grid_package/plotted_data.csv'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(SOURCE)
    data=data[(data.model=='theory2L')&data.suite.isin(['random7','random10'])]
    assert set(data.context_len)=={1,2,5,10,20,50,100,200,300,400,500,600,800,1000,1200,1400,1600,1800,2000}
    plt.rcParams.update({'font.size':20,'axes.titlesize':20,'axes.labelsize':20,'xtick.labelsize':16,'ytick.labelsize':16,
                         'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans']})
    fig=plt.figure(figsize=(21,25),layout='constrained')
    fig.get_layout_engine().set(w_pad=.02,h_pad=.02,wspace=0,hspace=0)
    sub=fig.subfigures(3,3,width_ratios=[.05,1,1],hspace=.025,wspace=0)
    for r,graph in enumerate(['chain','tree','general']):
        sub[r,0].text(.5,.5,graph.title(),rotation=90,ha='center',va='center',fontsize=24,fontweight='bold')
        for c,nodes in enumerate([7,10]):
            d=data[(data.suite==f'random{nodes}')&(data.graph==graph)]
            assert d.seed.nunique()==3 and len(d)==19*nodes*3
            sf=sub[r,c+1];axes=sf.subplots(2,2,sharex=True,sharey=False)
            block(axes,d,True)
            pernode=[axes[0,0],axes[0,1],axes[1,0]]
            lower=min(a.get_ylim()[0] for a in pernode);upper=max(a.get_ylim()[1] for a in pernode)
            for a in pernode:a.set_ylim(lower,upper)
            avg=axes[1,1];avg.set_ylim(0,.8);avg.set_yticks(np.arange(0,.81,.2))
            inset=avg.inset_axes([.35,.23,.61,.36])
            detail=d[d.context_len>=500]
            for method in ['model','naive','bayes']:
                curve(inset,detail,'kl_'+method,'Bayes' if method=='bayes' else LABELS[method],COLORS[method])
            inset.set_xlim(440,2060);inset.set_ylim(-.001 if nodes==7 else -.002,.04 if nodes==7 else .08)
            inset.set_xticks([500,1200,2000]);inset.set_yticks([0,.02,.04] if nodes==7 else [0,.04,.08])
            inset.tick_params(labelsize=11,pad=1);inset.grid(alpha=.25)
            inset.set_title('500–2000 examples',fontsize=12,pad=3)
            avg.indicate_inset_zoom(inset,edgecolor='crimson',linestyle='--',alpha=.65)
            if c==1:
                for a in axes[:,0]:a.set_ylabel(' ')
            if r==0:sf.suptitle(f'{nodes} nodes',fontsize=24,fontweight='bold')
    save(fig,OUT/'random_dag_theory_grid_full')
    (OUT/'provenance.json').write_text(json.dumps(dict(commit=os.environ['GIT_COMMIT'],source=str(SOURCE),model='theory2L',seeds=[1111,2222,3333],baseline_floor=.01,model_floor=1e-6),indent=2))
    print('PASS: theory-only paper figure, 7 nodes left / 10 nodes right',flush=True)

if __name__=='__main__':main()
