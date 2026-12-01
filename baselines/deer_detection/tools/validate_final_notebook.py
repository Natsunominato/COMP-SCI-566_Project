"""Exercise the notebook's final-mode code branch using synthetic input only."""
from pathlib import Path
import json
import argparse
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    import nbformat
    from nbclient import NotebookClient
    from ohdeer.demo import generate
    from ohdeer.data import validate_manifest,write_json
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',default='outputs/notebook_final_validation')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1];work=Path(args.output).resolve()
    work.mkdir(parents=True,exist_ok=True)
    raw=work/'raw';manifest=generate(raw,24);data=validate_manifest(manifest,raw)
    for i,r in enumerate(data['images']):r['split']='train' if i<16 else 'val'
    write_json(work/'manifest.json',data)
    write_json(work/'history.json',{'image_ids':[data['images'][16]['image_id'],data['images'][17]['image_id']]})
    write_json(work/'config.json',dict(n_features=32,max_side=160,negative_per_image=8,
               jitter_per_box=1,scan_positive_per_box=2,hard_negative_rounds=0,
               svm_class_weight=None,allow_unverified_background=False,
               fractions=[.20,.25,.32,.40],aspect_ratios=[1.0],stride_fraction=.25,batch_size=4096))
    kernel=work/'jupyter'/'kernels'/'ohdeer-final-test';kernel.mkdir(parents=True,exist_ok=True)
    (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
                                             'display_name':'OhDeer final branch test','language':'python'}),encoding='utf-8')
    for key,value in {'JUPYTER_PATH':work/'jupyter','JUPYTER_RUNTIME_DIR':work/'runtime',
                      'JUPYTER_CONFIG_DIR':work/'config','IPYTHONDIR':work/'ipython'}.items():os.environ[key]=str(value)
    notebook=nbformat.read(root/'notebooks'/'OhDeer_Baseline_Colab.ipynb',as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        tag=cell.get('metadata',{}).get('tags',[])
        if tag==['mode']:
            cell.source=f'MODE="real"\nEXPERIMENT="final"\nDATA_ROOT=Path({str(raw)!r})\nOUTPUT=PROJECT/"outputs"/"synthetic_final"\n'
        elif tag==['real_prepare']:
            cell.source=f'''import shutil
MANIFEST=Path({str(work/'manifest.json')!r})
IMAGE_ROOT=DATA_ROOT
shutil.copy2({str(work/'config.json')!r},PROJECT/'configs'/'kaggle_final.json')
shutil.copy2({str(work/'history.json')!r},PROJECT/'configs'/'midterm_evaluation_history.json')
'''
    NotebookClient(notebook,timeout=300,kernel_name='ohdeer-final-test',
                   resources={'metadata':{'path':str(work)}}).execute()
    nbformat.write(notebook,work/'executed_notebook.ipynb')
    summary=json.loads((work/'ohdeer_colab_project'/'outputs'/'synthetic_final'/'final_summary.json').read_text())
    assert summary['test']['dataset_kind']=='synthetic'
    result={'all_code_cells_executed':True,'code_cells':sum(c.cell_type=='code' for c in notebook.cells),
            'branch':'real-mode final pipeline with synthetic fixture replacing data preparation',
            'dataset_kind':'synthetic','google_colab_executed':False,
            'note':'Does not validate actual Google hosting or real Kaggle notebook execution.'}
    write_json(work/'validation.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
