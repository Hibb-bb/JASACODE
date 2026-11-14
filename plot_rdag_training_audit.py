"""Compare frozen CE-run training logs; no new training or evaluation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rebuttal_kl import ROOT,SEEDS,get_manifest

OUT=ROOT/'training_audit'
OUT.mkdir(parents=True,exist_ok=True)
models=[m for m in get_manifest()['models'] if m['suite'] in ['random7','random10'] and m['label'].endswith(', CE')]
fig,axes=plt.subplots(2,3,figsize=(17,9),layout='constrained')
rows=[]
for m in models:
    theory='Theory' in m['label'];color='C0' if theory else 'C7'
    label='Theory 2L/1H' if theory else 'Original 12L/8H'
    r=0 if m['suite']=='random7' else 1
    series=[[],[],[]]
    for seed in SEEDS:
        path=Path(m['config'])/f"rdag_seed{seed}_{m['suffix']}"/'logs/version_0/metrics.csv'
        df=pd.read_csv(path)
        train=df.dropna(subset=['train/loss_step']).groupby('step')['train/loss_step'].mean()
        val=df.dropna(subset=['val/tv_true']).groupby('step')[['val/loss','val/tv_true']].mean()
        window=max(1,round(2000/np.median(np.diff(train.index))))
        series[0].append(train.rolling(window,min_periods=1).mean())
        series[1].append(val['val/loss']);series[2].append(val['val/tv_true'])
        best=val['val/tv_true'].idxmin()
        rows.append(dict(suite=m['suite'],model=label,seed=seed,config=m['config'],steps=int(train.index.max()+1),train_last5k=train[train.index>=45000].mean(),train_35to40k=train[(train.index>=35000)&(train.index<40000)].mean(),val_loss_at_best_tv=val.loc[best,'val/loss'],best_val_tv=val.loc[best,'val/tv_true'],best_step=int(best+1),last_val_loss=val['val/loss'].iloc[-1],last_val_tv=val['val/tv_true'].iloc[-1]))
        axes[r,2].scatter(best+1,val.loc[best,'val/tv_true'],color=color,s=25,zorder=5)
    for c,ss in enumerate(series):
        d=pd.concat(ss,axis=1)
        mean=d.mean(axis=1);std=d.std(axis=1)
        ax=axes[r,c];ax.plot(d.index+1,mean,color=color,label=label)
        ax.fill_between(d.index+1,mean-std,mean+std,color=color,alpha=.18)
        ax.grid(alpha=.3);ax.set_xlabel('Training steps')
        ax.set_title(f"{m['nodes']} nodes: "+['Training CE (2k-step rolling mean)','Validation CE','Validation TV (selection metric)'][c])
        ax.set_ylabel(['Cross-entropy','Cross-entropy','TV distance'][c])
for ax in axes.flat:ax.legend()
fig.suptitle('Random-DAG training: selected CE configurations, mean ± SD over 3 seeds')
for ext in ['png','pdf']:fig.savefig(OUT/f'training_validation.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
pd.DataFrame(rows).to_csv(OUT/'selected_runs.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False),flush=True)
# All stage-1 CE candidates: detect whether one chosen configuration is atypical.
fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
hpo=[]
for r,nodes in enumerate([7,10]):
    root=Path(next(m['config'] for m in models if m['nodes']==nodes)).parent
    for c,arch in enumerate(['gpt2','theory']):
        for config in sorted(root.glob(arch+'_ce_*')):
            paths=list(config.glob('rdag_seed1111_*/logs/version_0/metrics.csv'))
            if not paths:continue
            df=pd.read_csv(paths[0]).dropna(subset=['val/tv_true'])
            v=df.groupby('step')['val/tv_true'].mean()
            axes[r,c].plot(v.index+1,v,label=config.name.replace(arch+'_ce_',''))
            hpo.append(dict(nodes=nodes,arch=arch,config=config.name,best_val_tv=v.min(),best_step=int(v.idxmin()+1)))
        axes[r,c].set_title(f'{nodes} nodes: {arch}, seed 1111');axes[r,c].set_xlabel('Training steps');axes[r,c].set_ylabel('Validation TV');axes[r,c].grid(alpha=.3);axes[r,c].legend(fontsize=9)
for ext in ['png','pdf']:fig.savefig(OUT/f'hpo_validation.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
pd.DataFrame(hpo).to_csv(OUT/'hpo_candidates.csv',index=False)
print('PASS training audit figures saved',flush=True)
