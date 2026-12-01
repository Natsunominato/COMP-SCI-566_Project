"""Measure serial latency after the final evaluation, without selecting model settings."""
from pathlib import Path
import argparse
import platform
import sys
import time
import joblib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ohdeer.data import read_json,write_json,image_path,load_image
from ohdeer.pipeline import scan
from ohdeer.final_protocol import digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-output',default='outputs/final')
    parser.add_argument('--image-root',required=True)
    parser.add_argument('--count',type=int,default=20)
    args=parser.parse_args();root=Path(args.final_output)
    if not (root/'final_summary.json').exists():raise ValueError('Finish the final evaluation before timing')
    if args.count<1:raise ValueError('Positive count required')
    artifact=joblib.load(root/'model_calibrated.joblib');cfg=artifact['config']
    order=read_json(root/'test'/'inference.json')['image_ids'][:args.count]
    by_id={r['image_id']:r for r in read_json(root/'test_manifest.json')['images']}
    times=[]
    # Warm up code paths; the first measured frame remains in the reported sample.
    first=by_id[order[0]];gray,_=load_image(image_path(args.image_root,first['path']),cfg['max_side'])
    scan(gray,artifact['svm'],artifact['feature_spec'],cfg)
    for key in order:
        r=by_id[key];start=time.perf_counter()
        gray,_=load_image(image_path(args.image_root,r['path']),cfg['max_side'])
        _,_,count=scan(gray,artifact['svm'],artifact['feature_spec'],cfg)
        elapsed=time.perf_counter()-start;times.append(elapsed)
        print(f'Serial timing: {len(times)}/{len(order)}, {elapsed:.3f}s',flush=True)
    result={'images':len(times),'image_ids':order,'mean_seconds':float(np.mean(times)),
            'median_seconds':float(np.median(times)),'p95_seconds':float(np.quantile(times,.95)),
            'inference_workers':1,'selection':'First images in frozen test inference order; one warm-up before measurements',
            'timing_scope':'Read, grayscale/downscale, integral images, Haar features, SVM and NMS; no visualization or model loading',
            'hardware':platform.platform()+' / '+platform.processor(),
            'model_sha256':digest(root/'model_calibrated.joblib'),
            'note':'One CPU benchmark sample; hardware and concurrent activity affect results. No accuracy computed or parameters selected.'}
    write_json(root/'serial_benchmark.json',result);print(result['mean_seconds'])


if __name__=='__main__':main()
