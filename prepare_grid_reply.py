"""Grid-only reply package; style from Dennis's 50b681d plot_grid.py.

Reuses saved KL summaries, never recalculates metrics or trains models.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare_reply_figures import block, save, TITLE, curve, COLORS, LABELS
from package_response_figures import SOURCE, figure

PROJECT=Path(__file__).resolve().parent
ROOT=PROJECT/'runs/kl/rebuttal_2026-11-11'
OUT=PROJECT/'rebuttal_second_round/response_grid_package'
STYLE='50b681d544a2c336a3398693f82f1702d430cae9'
SUITES=['mixed7','disjoint7','random7','random10']
# Explicit averaged-panel ranges, shared between architectures within a suite.
# Zoom ranges do not inherit per-node Naive limits.
AVG_ZOOM={'mixed7':(-.001,.04),'disjoint7':(-.001,.04),
          'random7':(-.001,.04),'random10':(-.002,.08)}
AVG_FULL={suite:(0,.8) for suite in SUITES}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    pdfdir=OUT/'response_imgs_2/mixed_graph';pdfdir.mkdir(parents=True,exist_ok=True)
    old=pd.read_csv(ROOT/'final_reply_clip001/plotted_data.csv')
    old=old[old.suite.isin(SUITES)].copy()
    long=pd.read_csv(ROOT/'random_long_context2000/results.csv')
    long['model']=long.model.map({'gpt2':'original','theory':'theory2L'})
    keys=['suite','model','seed','graph','context_len','target_index']
    overlap=old[(old.suite.str.startswith('random'))&(old.context_len==500)]
    check=overlap.merge(long[long.context_len==500],on=keys,suffixes=('_old','_new'),validate='one_to_one')
    assert len(check)==len(overlap)
    for metric in ['model','naive','bayes']:
        np.testing.assert_allclose(check[f'kl_{metric}_old'],check[f'kl_{metric}_new'],rtol=0,atol=2e-5 if metric=='model' else 1e-10)
    data=pd.concat([old[~(old.suite.str.startswith('random')&(old.context_len>=500))],long],ignore_index=True)
    assert not data.duplicated(keys).any()
    data.to_csv(OUT/'plotted_data.csv',index=False)
    plt.rcParams.update({'font.size':20,'axes.titlesize':20,'axes.labelsize':20,'xtick.labelsize':16,'ytick.labelsize':16,
                         'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans']})
    manifest=[];limits=[];main_tex='% BEGIN GRID MAIN FIGURES\n';appendix_tex='% BEGIN GRID APPENDIX FIGURES\n'
    main_tex+=('Models are trained with cross-entropy. Counting baselines are projected to $[0.01,0.99]$; '
               'Transformer predictions retain the numerical floor $10^{-6}$. Curves show means and error bars show standard deviations across three seeds. '
               'The averaged-node panels use independent vertical ranges. Full-range grids are in Appendix~\\ref{app:additional-figures}.\n\n')
    for suite in SUITES:
        random=suite.startswith('random')
        graphs=['chain','tree','general'] if suite!='disjoint7' else ['lag1','lag2','lag3']
        for zoom in [True,False]:
            lo=500 if random else 300
            hi=2000 if random else 500
            kind=f'grid_zoom{lo}_{hi}' if zoom else 'grid_full'
            fig=plt.figure(figsize=(21,25),layout='constrained')
            fig.get_layout_engine().set(w_pad=.02,h_pad=.02,wspace=0,hspace=0)
            sub=fig.subfigures(3,3,width_ratios=[.05,1,1],hspace=.025,wspace=0)
            for r,graph in enumerate(graphs):
                label=graph.title() if random or suite=='mixed7' else 'Lag-'+graph[-1]
                sub[r,0].text(.5,.5,label,rotation=90,ha='center',va='center',fontsize=24,fontweight='bold')
                for c,model in enumerate(['original','theory2L']):
                    d=data[(data.suite==suite)&(data.graph==graph)&(data.model==model)]
                    if zoom:d=d[d.context_len.between(lo,hi)]
                    assert d.seed.nunique()==3
                    sf=sub[r,c+1];axes=sf.subplots(2,2,sharex=True,sharey=False)
                    block(axes,d,random)
                    # Match the first three per-node scales, but keep (d) independent.
                    pernode=[axes[0,0],axes[0,1],axes[1,0]]
                    bottom=min(a.get_ylim()[0] for a in pernode);top=max(a.get_ylim()[1] for a in pernode)
                    for a in pernode:a.set_ylim(bottom,top)
                    avg=axes[1,1];yl=(AVG_ZOOM if zoom else AVG_FULL)[suite]
                    # Zoom keeps all error bars; full uses the requested 0--0.8 range.
                    outside=[]
                    for method in ['model','naive','bayes']+([] if random else ['union_bayes']):
                        v=d.groupby(['context_len','seed'])[f'kl_{method}'].mean().unstack('seed')
                        upper=(v.mean(axis=1)+v.std(axis=1)).max()
                        lower=(v.mean(axis=1)-v.std(axis=1)).min()
                        if zoom:
                            assert upper<yl[1],(suite,kind,model,method,'upper limit')
                            assert lower>yl[0],(suite,kind,model,method,'lower limit')
                        elif upper>yl[1] or lower<yl[0]:
                            outside.append(dict(method=method,min=float(lower),max=float(upper)))
                    avg.set_ylim(*yl)
                    avg.set_yticks(np.linspace(0, .04 if zoom and suite!='random10' else .08,5) if zoom else np.arange(0,.81,.2))
                    if not zoom:
                        inset=avg.inset_axes([.35,.23,.61,.36])
                        detail=d[d.context_len.between(lo,hi)]
                        for method in ['model','naive','bayes']+([] if random else ['union_bayes']):
                            curve(inset,detail,'kl_'+method,LABELS[method],COLORS[method])
                        pad=(hi-lo)*.04
                        inset.set_xlim(lo-pad,hi+pad)
                        inset.set_ylim(*AVG_ZOOM[suite])
                        inset.set_xticks([500,1200,2000] if random else [300,400,500])
                        inset.set_yticks([0,.04,.08] if suite=='random10' else [0,.02,.04])
                        inset.tick_params(labelsize=11,pad=1)
                        inset.grid(alpha=.25)
                        inset.set_title(f'{lo}–{hi} examples',fontsize=12,pad=3)
                        for spine in inset.spines.values():spine.set_edgecolor('0.4')
                        avg.indicate_inset_zoom(inset,edgecolor='crimson',linestyle='--',alpha=.65)
                    limits.append(dict(suite=suite,kind=kind,graph=graph,model=model,average_ylim=yl,per_node_ylim=[bottom,top],outside_average_range=outside,
                                       inset_xlim=[lo,hi] if not zoom else None,inset_ylim=AVG_ZOOM[suite] if not zoom else None))
                    if c==1:
                        for a in axes[:,0]:a.set_ylabel(' ')
                    if r==0:sf.suptitle('GPT-2 (12L8H)' if c==0 else 'Theory (2L1H)',fontsize=24,fontweight='bold')
            name=f'{suite}_kl_clip001_{kind}'
            save(fig,OUT/name)
            shutil.copy2(OUT/(name+'.pdf'),pdfdir/(name+'.pdf'))
            manifest.append(dict(file=name+'.pdf',sha256=hashlib.sha256((pdfdir/(name+'.pdf')).read_bytes()).hexdigest()))
            interpretation=('The persistent gap from the true-parent Bayesian baseline after hyperparameter tuning highlights the difficulty of in-context inference across random DAGs.' if random else
                            'Performance close to the union-parent baseline suggests limited adaptation to the graph in each context, even with only three graphs.' if suite=='mixed7' else
                            'Although the two-layer Transformer outperforms the union-parent baseline, its gap from the true-parent baseline shows that even this simpler graph family remains challenging.')
            caption=(interpretation+' '+TITLE[suite]+f'. Context range {lo if zoom else 1}--{hi}. Rows: '+', '.join(g.title() if g in ['chain','tree','general'] else 'Lag-'+g[-1] for g in graphs)+
                     '. Columns: GPT-2 (12L8H) and theory construction (2L1H). Each block shows per-node KL for (a) Transformer, (b) true-parent Bayes, and (c) Naive; (d) shows the average across nodes with an independent vertical range.')
            if random:caption+=' Bayes uses the true parents.'
            if not zoom:caption+=f' Panel (d) uses a vertical range of 0--0.8; values outside this range are not shown. Its inset magnifies {lo}--{hi} context examples; dashed boxes mark the magnified region. Colors and error bars are unchanged.'
            tex=figure(name+'.pdf',caption,f'fig:reply-{suite}-{kind.replace("_","-")}',grid=True)
            if zoom:main_tex+=tex
            else:appendix_tex+=tex
    heading='\\clearpage\n\\appendix\n\\section{Additional experimental figures}\n\\label{app:additional-figures}\n'
    original=SOURCE.read_text();response=original
    pos=response.index('\\changes XXX',response.index('\\reviewerresponse{2}'))
    response=response[:pos]+main_tex+response[pos:]
    pos=response.index('\\newpage',response.index('\\changes XXX',response.index('\\reviewerresponse{3}')))
    response=response[:pos]+heading+response[pos:]
    pos=response.index('\\bibliographystyle{agsm}')
    response=response[:pos]+appendix_tex+response[pos:]
    restored=response
    for addition in [main_tex,heading,appendix_tex]:restored=restored.replace(addition,'',1)
    assert restored==original
    for name,text in [('main_figures_insert.tex',main_tex),('appendix_figures_insert.tex',appendix_tex),('appendix_heading_insert.tex',heading),('response_with_figures.tex',response)]:
        (OUT/name).write_text(text)
    (OUT/'manifest.json').write_text(json.dumps(dict(commit=os.environ['GIT_COMMIT'],style_source=STYLE,files=manifest,axes=limits),indent=2))
    (OUT/'README.txt').write_text('Upload response_imgs_2/mixed_graph PDFs. Use main_figures_insert.tex to REPLACE the previous main figure insert; use appendix_figures_insert.tex to REPLACE the previous appendix grid insert. Four zoom grids in the main reply; four full grids in the appendix. No comparison-only figures or nested graphs. Random DAG: 500–2000 zoom, 1–2000 full; others: 300–500 zoom, 1–500 full.\nresponse_with_figures.tex is based on the originally supplied letter, NOT a current Overleaf download. Prefer snippets if the letter has since changed. All original letter text is preserved. LaTeX not compiled: external Overleaf assets are unavailable.\n')
    with zipfile.ZipFile(OUT/'response_grid_package.zip','w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.glob('*.tex')):z.write(path,path.name)
        for name in ['README.txt','manifest.json']:z.write(OUT/name,name)
        for path in sorted(pdfdir.glob('*.pdf')):z.write(path,str(path.relative_to(OUT)))
    print('PASS: eight grids; four main zoom, four appendix full; original letter text preserved',flush=True)

if __name__=='__main__':main()
