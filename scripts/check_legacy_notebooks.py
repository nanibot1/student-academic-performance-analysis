"""Execute preserved notebooks in memory; report only success/error, not saved outputs."""
import json
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
paths=['notebooks/final_project.ipynb','individual-contributions/regression_analysis.ipynb',
       'individual-contributions/machine_learning.ipynb']
for name in paths:
    path=ROOT/name
    notebook=nbformat.read(path,as_version=4)
    for c in notebook.cells:
        if c.cell_type=='code':
            c.outputs=[]
            c.execution_count=None
    try:
        NotebookClient(notebook,timeout=120,kernel_name='python3',
                       resources={'metadata':{'path':str(path.parent)}}).execute()
        result={'path':name,'status':'executed'}
    except Exception as exc:
        error_cell=next((i for i,c in enumerate(notebook.cells)
                        if any(o.get('output_type')=='error' for o in c.get('outputs',[]))),None)
        result={'path':name,'status':'error','exception_type':type(exc).__name__,'cell':error_cell}
    print('LEGACY_JSON '+json.dumps(result),flush=True)
