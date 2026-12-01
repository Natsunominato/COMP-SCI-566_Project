"""Evaluate already-frozen historical models on the same final test; never tune them."""
from pathlib import Path
import argparse
import csv
import sys
import joblib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ohdeer.data import read_json,write_json
from ohdeer.pipeline import predict,detection_metrics
from ohdeer.final_protocol import digest,load_predictions,concise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-output',required=True)
    parser.add_argument('--image-root',required=True)
    parser.add_argument('--model',action='append',required=True,help='LABEL=trusted_model.joblib')
    args=parser.parse_args();root=Path(args.final_output)
    if not (root/'final_summary.json').exists():raise ValueError('Finish the frozen final experiment first')
    manifest=root/'test_manifest.json'
    records=[r for r in read_json(manifest)['images'] if r['split']=='val']
    rows=[]
    for item in args.model:
        label,path=item.split('=',1)
        if not label or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in label):
            raise ValueError('Use a simple alphanumeric model label')
        folder=root/'comparison'/label
        if folder.exists():raise FileExistsError('Historical model already evaluated: '+label)
        folder.mkdir(parents=True)
        artifact=joblib.load(path)
        artifact['config'].update(max_val_images=None,batch_size=4096,score_threshold=0.)
        temporary=folder/'frozen_model.joblib';joblib.dump(artifact,temporary)
        predict(manifest,args.image_root,temporary,folder)
        metrics=concise(detection_metrics(records,load_predictions(folder),.5,0))
        metrics.update(model=label,training_images=len(artifact['training_ids']),
                       n_features=artifact['config']['n_features'],original_model_sha256=digest(path),
                       mean_seconds=read_json(folder/'inference.json')['mean_seconds'])
        write_json(folder/'metrics.json',metrics);rows.append(metrics)
    final=read_json(root/'final_summary.json')
    row=dict(final['test']['at_zero'],model='final_full_train',training_images=final['protocol']['counts']['train'],
             n_features=read_json(root/'config.json')['n_features'],mean_seconds=final['test']['timing']['mean_seconds'])
    rows.append(row)
    write_json(root/'comparison'/'summary.json',rows)
    with (root/'comparison'/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        columns=['model','training_images','n_features','precision','recall','f1','ap_at_iou','mean_seconds']
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    print('Frozen-model comparison complete; no settings selected using final-test results.')


if __name__=='__main__':main()
