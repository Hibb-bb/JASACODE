"""Compare frozen 2L/1H results on a common KL axis; no new evaluations."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent/'runs/kl/rebuttal_2026-11-11'
OUT=ROOT/'family_overlay'
OUT.mkdir(exist_ok=True)
df=pd.read_csv(ROOT/'final_reply_clip001/plotted_data.csv')
df=df[(df.model=='theory2L') & df.suite.isin(['mixed7','random7']) & (df.context_len>=300)]
keys=['suite','graph','context_len','target_index','seed']
assert not df.duplicated(keys).any()
assert set(df.seed)=={1111,2222,3333}
np.testing.assert_allclose(df[df.suite=='random7'].kl_naive,df[df.suite=='random7'].kl_union_bayes,atol=1e-12)
metrics=['kl_model','kl_naive','kl_bayes','kl_union_bayes']
per_seed=df.groupby(['suite','graph','context_len','seed'])[metrics].mean()
stats=per_seed.groupby(['suite','graph','context_len']).agg(['mean','std'])
stats.to_csv(OUT/'curve_values.csv')
plt.rcParams.update({'font.size':13,'axes.titlesize':17,'axes.labelsize':14})
fig,axes=plt.subplots(1,3,figsize=(16,5.7),sharex=True,sharey=True)
lines=[('mixed7','kl_model','2L/1H: 3-mixed training','#0072B2','-','D'),
       ('random7','kl_model','2L/1H: random-DAG training','#9467bd','-','D'),
       ('mixed7','kl_union_bayes','Union parents: 3-mixed family','#D55E00','-','s'),
       ('mixed7','kl_naive','Naive: 3-mixed evaluation','#E69F00','--','o'),
       ('random7','kl_naive','Naive: random-DAG evaluation','#E69F00','-','o'),
       ('mixed7','kl_bayes','True parents: 3-mixed evaluation','#009E73','--','o'),
       ('random7','kl_bayes','True parents: random-DAG evaluation','#009E73','-','o')]
for ax,graph in zip(axes,['tree','chain','general']):
    for suite,col,label,color,style,marker in lines:
        d=stats.loc[(suite,graph)]
        ax.errorbar(d.index,d[col]['mean'],yerr=d[col]['std'],color=color,linestyle=style,marker=marker,
                    linewidth=2 if col=='kl_model' else 1.4,markersize=5,capsize=3,label=label,
                    zorder=4 if col=='kl_model' else 2)
    ax.set_title(graph.title());ax.set_xlabel('Number of Examples');ax.set_xticks([300,400,500]);ax.grid(alpha=.25)
axes[0].set_ylabel('KL Divergence');axes[0].set_ylim(bottom=0)
fig.suptitle('7 nodes: same 2L/1H architecture, different training graph families',fontsize=19)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.07),ncol=3,fontsize=11)
fig.text(.5,.012,'Baselines clipped at 0.01; Transformer unchanged. Mean ± SD across 3 seeds. Test samples differ across the two evaluations.',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.27,1,.94))
for ext in ['png','pdf']:fig.savefig(OUT/f'2l_family_overlay.{ext}',dpi=200,bbox_inches='tight')
plt.close(fig)
# Compact endpoint table separates absolute model quality from baseline strength.
table=stats.xs(500,level='context_len').xs('mean',level=1,axis=1)
table.to_csv(OUT/'at_500.csv')
print(table.to_string(),flush=True)
(OUT/'provenance.json').write_text(json.dumps(dict(commit=os.environ['GIT_COMMIT'],source=str(ROOT/'final_reply_clip001/plotted_data.csv'),baseline_floor=.01,model_epsilon=1e-6,paired_test_samples=False),indent=2))
print('PASS: existing curves reused; random Naive equals random union; no new inference',flush=True)
