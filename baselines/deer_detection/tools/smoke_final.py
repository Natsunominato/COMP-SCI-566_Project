"""Exercise the complete final protocol on synthetic shapes, never real deer."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ohdeer.demo import generate
from ohdeer.data import validate_manifest,write_json,read_json
from ohdeer.final_protocol import main as run_final
from ohdeer.infer import main as infer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='outputs/final_smoke')
    args=parser.parse_args();root=Path(args.output)
    if root.exists():raise FileExistsError('Use a new output directory for the smoke check')
    manifest=generate(root/'raw',24);data=validate_manifest(manifest,root/'raw')
    for i,r in enumerate(data['images']):r['split']='train' if i<16 else 'val'
    write_json(root/'manifest.json',data)
    write_json(root/'history.json',{'image_ids':[data['images'][16]['image_id'],data['images'][17]['image_id']]})
    write_json(root/'config.json',dict(n_features=32,max_side=160,negative_per_image=8,
               jitter_per_box=1,scan_positive_per_box=2,hard_negative_rounds=0,
               svm_class_weight=None,allow_unverified_background=False,
               fractions=[.20,.25,.32,.40],aspect_ratios=[1.0],stride_fraction=.25,batch_size=4096))
    command=['--manifest',str(root/'manifest.json'),'--image-root',str(root/'raw'),
             '--history',str(root/'history.json'),'--config',str(root/'config.json'),
             '--output',str(root/'run')]
    run_final(command)
    summary=read_json(root/'run'/'final_summary.json')
    assert summary['test']['dataset_kind']=='synthetic'
    assert summary['protocol']['counts']=={'train':16,'development':2,'test':6}
    try:run_final(command+['--stage','test'])
    except FileExistsError:pass
    else:raise AssertionError('Repeated final evaluation was not rejected')
    infer(['--model',str(root/'run'/'model_calibrated.joblib'),
           '--images',str(root/'raw'/'images'),'--max-images','2','--output',str(root/'unlabeled')])
    assert read_json(root/'unlabeled'/'inference_summary.json')['images']==2
    print('SYNTHETIC FINAL-PROTOCOL AND UNLABELED-INFERENCE CHECK PASSED')


if __name__=='__main__':main()
