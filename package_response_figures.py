"""Package selected PDFs and insert figure-only LaTeX into the supplied letter."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

PROJECT = Path(__file__).resolve().parent
SOURCE = Path('/home/bgz1526/.codex/attachments/0e7a9e10-6977-454a-aaaf-0bf2256481e8/Pasted text.txt')
FIGURES = PROJECT / 'runs/kl/rebuttal_2026-11-11/final_reply_clip001'
OUT = PROJECT / 'rebuttal_second_round/response_figure_package'
SUITES = [('random7', 'Random-DAG training with 7 nodes', 'Tree, Chain, and General'),
          ('random10', 'Random-DAG training with 10 nodes', 'Tree, Chain, and General'),
          ('mixed7', 'Mixed Tree/Chain/General training with 7 nodes', 'Tree, Chain, and General'),
          ('disjoint7', 'Disjoint graph-family training with 7 nodes', 'Lag-1, Lag-2, and Lag-3')]

def figure(filename, caption, label, grid=False):
    options = r'width=\textwidth,height=0.78\textheight,keepaspectratio' if grid else r'width=\textwidth'
    return ('\\begin{figure}[' + ('p' if grid else 'htbp') + ']\n'
            '    \\centering\n'
            f'    \\includegraphics[{options}]{{response_imgs_2/mixed_graph/{filename}}}\n'
            f'    \\caption{{{caption}}}\n'
            f'    \\label{{{label}}}\n'
            '\\end{figure}\n\n')

def main():
    pdfdir=OUT/'response_imgs_2'/'mixed_graph'
    pdfdir.mkdir(parents=True,exist_ok=True)
    for kind in ['comparison_zoom300','grid_full','grid_zoom300']:
        old=pdfdir/f'nested7_kl_clip001_{kind}.pdf'
        if old.exists() and old.read_bytes()==(FIGURES/'nested7'/f'{kind}.pdf').read_bytes():
            old.unlink()
    copied=[]
    def copy(suite,kind):
        name=f'{suite}_kl_clip001_{kind}.pdf'
        src=FIGURES/suite/(kind+'.pdf')
        assert src.read_bytes().startswith(b'%PDF-'),src
        shutil.copy2(src,pdfdir/name)
        old=pdfdir.parent/name
        if old.exists() and old.read_bytes()==src.read_bytes():
            old.unlink()
        copied.append(dict(file=name,source=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
        return name

    main_tex='% BEGIN ADDED MULTIGRAPH MAIN FIGURES\n'
    main_tex+=(r'Figures~\ref{fig:reply-random-dag-zoom} and~\ref{fig:reply-mixed-disjoint-zoom} compare the two architectures at 300--500 context examples. '
               r'Full-range and per-node results are in Appendix~\ref{app:additional-figures}. ' '\n'
               r'For these four experiments, models are trained with cross-entropy on realized target values. '
               r'KL divergence is measured against the generating CPT probabilities. '
               r'Counting baselines are projected to $[0.01,0.99]$ before evaluation; empty conditioning cells use probability $1/2$. '
               r'Transformer predictions receive no additional projection (the existing numerical floor is $10^{-6}$). '
               r'Curves show means and error bars show standard deviations across three seeds.' '\n\n')
    shared=' Original construction uses 12-layer GPT-2. Theory construction uses two layers and one head. Naive uses all preceding nodes.'
    pairs=[(('random7','random10'),'fig:reply-random-dag-zoom',
            'Random-DAG training. Top: 7 nodes. Bottom: 10 nodes. Left to right in each row: evaluation on Tree, Chain, and General.'+shared+' Bayes uses the true parents.'),
           (('mixed7','disjoint7'),'fig:reply-mixed-disjoint-zoom',
            'Mixed graph-family training with 7 nodes. Top: mixed Tree/Chain/General, evaluated on Tree, Chain, and General. Bottom: disjoint graphs, evaluated on Lag-1, Lag-2, and Lag-3.'+shared+' The two Bayes baselines use true parents and union parents, respectively.')]
    for suites,label,caption in pairs:
        main_tex+='\\begin{figure}[htbp]\n    \\centering\n'
        for i,suite in enumerate(suites):
            name=copy(suite,'comparison_zoom300')
            if i: main_tex+='    \\par\\medskip\n'
            main_tex+=f'    \\includegraphics[width=\\textwidth]{{response_imgs_2/mixed_graph/{name}}}\n'
        main_tex+=f'    \\caption{{{caption}}}\n    \\label{{{label}}}\n\\end{{figure}}\n\n'
    main_tex+='% END ADDED MULTIGRAPH MAIN FIGURES\n\n'

    appendix_heading=('% BEGIN ADDED APPENDIX HEADING\n\\clearpage\n\\appendix\n'
                      '\\section{Additional experimental figures}\n\\label{app:additional-figures}\n'
                      '% END ADDED APPENDIX HEADING\n\n')
    appendix_tex=('% BEGIN ADDED MULTIGRAPH APPENDIX FIGURES\n\\clearpage\n'
                  '\\subsection{Mixed graph families and random-DAG training}\n'
                  'The following grids expand the comparisons in '
                  'Figures~\\ref{fig:reply-random-dag-zoom} and~\\ref{fig:reply-mixed-disjoint-zoom}. '
                  'They use the same predictions, baseline projection, and three-seed summaries.\n\n')
    for suite,title,graphs in SUITES:
        for kind in ['grid_full','grid_zoom300']:
            name=copy(suite,kind)
            caption=(title+'. '+('Full context range.' if kind=='grid_full' else 'Context range 300--500.')+
                     f' Rows, top to bottom: {graphs}. Columns: original construction and theory construction (2L/1H). '
                     'Each block shows per-node KL for (a) Transformer, (b) true-parent Bayes, and (c) Naive. Panel (d) shows the average across nodes. '
                     'Means and standard deviations are computed across three seeds.')
            appendix_tex+=figure(name,caption,f'fig:reply-{suite}-{kind.replace("_","-")}',grid=True)
            appendix_tex+='\\clearpage\n\n'
    appendix_tex+='% END ADDED MULTIGRAPH APPENDIX FIGURES\n\n'

    original=SOURCE.read_text()
    response=original
    # Insert immediately before the existing Changes paragraph of Response 2.
    start=response.index('\\reviewerresponse{2}')
    pos=response.index('\\changes XXX',start)
    response=response[:pos]+main_tex+response[pos:]
    # Existing supplementary TV figures become part of the new appendix.
    start=response.index('\\reviewerresponse{3}')
    pos=response.index('\\newpage',response.index('\\changes XXX',start))
    response=response[:pos]+appendix_heading+response[pos:]
    pos=response.index('\\bibliographystyle{agsm}')
    response=response[:pos]+appendix_tex+response[pos:]
    restored=response
    for addition in [main_tex,appendix_heading,appendix_tex]:
        assert restored.count(addition)==1
        restored=restored.replace(addition,'',1)
    assert restored==original, 'Existing letter text changed'
    assert len(copied)==12 and len({x['file'] for x in copied})==12
    assert main_tex.count('\\begin{figure}')==2
    assert 'nested7' not in response
    for item in copied: assert response.count('response_imgs_2/mixed_graph/'+item['file'])==1
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'response_with_figures.tex').write_text(response)
    (OUT/'main_figures_insert.tex').write_text(main_tex)
    (OUT/'appendix_heading_insert.tex').write_text(appendix_heading)
    (OUT/'appendix_figures_insert.tex').write_text(appendix_tex)
    (OUT/'manifest.json').write_text(json.dumps(copied,indent=2)+'\n')
    (OUT/'README.txt').write_text(
        'Upload the mixed_graph folder into the existing Overleaf response_imgs_2/\n'
        'folder. All 12 PDFs belong in response_imgs_2/mixed_graph/. New paths are\n'
        'relative to the JASA Special Issue document folder, with no folder prefix.\n'
        'Replace response.tex contents with response_with_figures.tex, or use the three\n'
        'insert snippets. Main figures go before Changes in Response 2; appendix heading\n'
        'goes after Changes in Response 3, before existing TV figures; appendix grids\n'
        'go before the bibliography. Existing text is preserved exactly.\n\n'
        'Selection: 4 comparison zoom PDFs form 2 two-row figures in the main letter,\n'
        'with one shared caption per figure. The appendix contains 8 full/zoom grids.\n'
        'Nested graphs are omitted. Individual four-panel PDFs repeat grid blocks and are\n'
        'not duplicated. Random-DAG tests here are Tree/Chain/General, not the separate\n'
        '20-random-test-DAG aggregate. New experiments use 3 seeds; existing single-graph\n'
        'and Sachs captions mentioning 10 seeds are unchanged.\n\n'
        'Validation: original text preserved by exact insertion-removal check; all 12\n'
        'PDF references exist and filenames are unique. No complete LaTeX compile was\n'
        'attempted: the supplied text depends on existing Overleaf style, bibliography,\n'
        'single-graph and Sachs assets not included in this package.\n')
    with zipfile.ZipFile(OUT/'response_figure_package.zip','w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.iterdir()):
            if path.is_file() and path.suffix!='.zip':z.write(path,path.name)
        for item in copied:z.write(pdfdir/item['file'],'response_imgs_2/mixed_graph/'+item['file'])
    print(f'PASS: 12 PDFs, two paired main figures, no nested graphs, insertion-only letter, ZIP: {OUT}')

if __name__=='__main__':main()
