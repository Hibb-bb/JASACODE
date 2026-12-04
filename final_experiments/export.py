"""Export only committed graph-family reproduction source and plotting data."""
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path
from .settings import PROJECT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=PROJECT/'outputs/JASACODE_graph_family_reproduction.zip')
    a=p.parse_args()
    paths=['README.md','pyproject.toml','uv.lock','train_mixed.py','train_random_dag.py',
           'plot_paper_random_dag.py','data','model','utils','final_experiments']
    result=subprocess.run(['/usr/bin/git','ls-files','-z','--',*paths],cwd=PROJECT,check=True,capture_output=True,timeout=30)
    names=sorted(n for n in result.stdout.decode().split('\0') if n)
    dirty=subprocess.run(['/usr/bin/git','diff','HEAD','--exit-code','--',*paths],cwd=PROJECT,capture_output=True,timeout=30)
    if dirty.returncode: raise RuntimeError('Commit reproduction files before exporting')
    commit=subprocess.run(['/usr/bin/git','rev-parse','HEAD'],cwd=PROJECT,check=True,capture_output=True,text=True,timeout=30).stdout.strip()
    manifest=dict(commit=commit,files={n:hashlib.sha256((PROJECT/n).read_bytes()).hexdigest() for n in names})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.output,'w',zipfile.ZIP_DEFLATED) as z:
        for name in names: z.write(PROJECT/name,'JASACODE_graph_family/'+name)
        z.writestr('JASACODE_graph_family/SOURCE_MANIFEST.json',json.dumps(manifest,indent=2))
    print(f'{a.output}: {len(names)} files; commit {commit}')

if __name__=='__main__': main()
