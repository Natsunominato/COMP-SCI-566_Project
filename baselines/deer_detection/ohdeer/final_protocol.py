"""Freeze a camera-isolated final experiment and calibrate using development data only."""
from pathlib import Path
from copy import deepcopy
import argparse
import csv
import hashlib
import json
import platform
import time
import joblib
import numpy as np
from PIL import Image
from .data import read_json, write_json, image_path
from .pipeline import config_from, train, predict, detection_metrics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def partition_records(data, seen_ids, bad_ids=()):
    """Previously inspected validation cameras are development data, never final test."""
    records=data['images'];by_id={r['image_id']:r for r in records}
    if not seen_ids or not set(seen_ids).issubset(by_id):
        raise ValueError('Known, nonempty historical evaluation IDs are required')
    if any(by_id[x]['split']!='val' for x in seen_ids):
        raise ValueError('Historical evaluation must belong to the original validation split')
    if any(r.get('group_id') in (None, '') or not r.get('sha256') for r in records):
        raise ValueError('Camera IDs and image hashes are required')
    seen_groups={str(by_id[x]['group_id']) for x in seen_ids}
    result={k:[] for k in ['train','development','test']}
    for rec in records:
        if rec['image_id'] in bad_ids:
            continue
        if rec['split']=='train':role='train'
        elif rec['split']=='val':
            role='development' if str(rec['group_id']) in seen_groups else 'test'
        else:raise ValueError('Unknown original split')
        result[role].append(deepcopy(rec))
    if any(not rows for rows in result.values()):
        raise ValueError('All three partitions must be nonempty')
    for field in ['image_id','group_id','sha256']:
        sets=[{str(r[field]) for r in rows} for rows in result.values()]
        if any(sets[i]&sets[j] for i in range(3) for j in range(i)):
            raise ValueError('Partition leakage: '+field)
    return result


def select_threshold(records, predictions, iou_threshold=.5):
    """Maximize detection F1 on development predictions; keep equal-score ties together."""
    metrics=detection_metrics(records,predictions,iou_threshold,0)
    if not predictions:
        return 0.,0.
    scores=np.array(sorted((float(p['score']) for p in predictions),reverse=True))
    precision=np.asarray(metrics['precision_curve']);recall=np.asarray(metrics['recall_curve'])
    f1=2*precision*recall/np.maximum(precision+recall,1e-12)
    ends=np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(scores)-1]
    best=ends[np.argmax(f1[ends])]
    if f1[best]<=0:return 0.,0.
    return float(scores[best]),float(f1[best])


def export_target_boxes(predictions, records, threshold, path):
    """Highest-scoring available box per image, without using truth to choose a target."""
    by_id={r['image_id']:r for r in records};selected={}
    for p in predictions:
        key=p['image_id']
        if key not in by_id:raise ValueError('Prediction outside export partition')
        score=float(p['score'])
        if not np.isfinite(score):raise ValueError('Nonfinite SVM score')
        if score>=threshold and (key not in selected or score>float(selected[key]['score'])):
            selected[key]=p
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['filename','x1','y1','x2','y2','score'])
        writer.writeheader()
        for key,p in sorted(selected.items()):
            r=by_id[key]
            box=np.asarray([p[k] for k in ['xmin','ymin','xmax','ymax']],float)
            if not np.isfinite(box).all() or not (0<=box[0]<box[2]<=r['width']+1e-6 and
                                                   0<=box[1]<box[3]<=r['height']+1e-6):
                raise ValueError('Invalid original-image box')
            writer.writerow(dict(filename=Path(r['path']).name,x1=box[0],y1=box[1],
                                 x2=box[2],y2=box[3],score=float(p['score'])))
    return {'images':len(records),'images_with_selected_box':len(selected),
            'availability':len(selected)/len(records),
            'selection':'Highest SVM score above the development-selected threshold; no reference-box matching',
            'limitation':'Availability is not localization recall. Multiple deer can make target identity ambiguous.'}


def load_predictions(folder):
    with (Path(folder)/'predictions.csv').open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def prepare(args, output):
    protocol=output/'protocol.json'
    if protocol.exists():
        saved=read_json(protocol)
        effective=config_from(args.config)
        effective.update(max_train_images=None,max_val_images=None,hard_negative_rounds=0)
        if saved['source_manifest_sha256']!=digest(args.manifest) or read_json(output/'config.json')!=effective:
            raise ValueError('Frozen protocol inputs changed; use a new output directory')
        return saved
    data=read_json(args.manifest);seen=set();history=[]
    for path in args.history:
        info=read_json(path);seen.update(info['image_ids'])
        history.append({'file':str(Path(path).resolve()),'sha256':digest(path)})
    bad=[];start=time.perf_counter()
    for i,r in enumerate(data['images']):
        try:
            path=image_path(args.image_root,r['path'])
            if digest(path)!=r['sha256']:raise ValueError('Image bytes changed since original manifest')
            with Image.open(path) as im:im.load()
        except (OSError,ValueError) as error:
            bad.append({'image_id':r['image_id'],'error':str(error)})
        if (i+1)%1000==0:print(f'Image integrity: {i+1}/{len(data["images"])}',flush=True)
    parts=partition_records(data,seen,{x['image_id'] for x in bad})
    cfg=config_from(args.config)
    cfg.update(max_train_images=None,max_val_images=None,hard_negative_rounds=0)
    write_json(output/'config.json',cfg)
    for role in ['development','test']:
        manifest={k:v for k,v in data.items() if k!='images'}
        manifest['images']=deepcopy(parts['train']+parts[role])
        for r in manifest['images']:
            r['split']='train' if r['image_id'] in {x['image_id'] for x in parts['train']} else 'val'
        manifest['evaluation_partition']=role
        write_json(output/f'{role}_manifest.json',manifest)
    with (output/'split_assignments.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['image_id','camera_id','partition','sha256']);w.writeheader()
        for role,rows in parts.items():
            for r in rows:w.writerow(dict(image_id=r['image_id'],camera_id=r['group_id'],partition=role,sha256=r['sha256']))
    summary={'protocol_version':1,'dataset_kind':data.get('dataset_kind','real'),'source_manifest_sha256':digest(args.manifest),
             'source_config_sha256':digest(args.config),'history':history,
             'counts':{k:len(v) for k,v in parts.items()},
             'camera_counts':{k:len({str(r['group_id']) for r in v}) for k,v in parts.items()},
             'excluded_images':bad,'integrity_check_seconds':time.perf_counter()-start,
             'partition_sha256':{k:digest(output/f'{k}_manifest.json') for k in ['development','test']},
             'threshold_rule':'Maximum development F1 at IoU 0.5; ties prefer the higher score threshold',
             'test_policy':'Original validation camera groups absent from recorded historical inference IDs. No tuning after final test.',
             'limitation':'This is a component-specific split, not yet a team-approved common benchmark. Historical camera usage is based on supplied run records.'}
    write_json(protocol,summary);return summary


def concise(metrics):
    return {k:v for k,v in metrics.items() if not k.endswith('_curve')}


def evaluate_partition(output,role,threshold):
    data=read_json(output/f'{role}_manifest.json');records=[r for r in data['images'] if r['split']=='val']
    folder=output/role;inf=read_json(folder/'inference.json')
    if inf['manifest_sha256']!=digest(output/f'{role}_manifest.json') or set(inf['image_ids'])!={r['image_id'] for r in records}:
        raise ValueError('Inference does not match the frozen partition')
    pred=load_predictions(folder)
    zero=detection_metrics(records,pred,.5,0)
    calibrated=detection_metrics(records,pred,.5,threshold)
    summary={'partition':role,'dataset_kind':data.get('dataset_kind','real'),'at_zero':concise(zero),'at_development_threshold':concise(calibrated),
             'threshold':threshold,'timing':{k:inf[k] for k in ['mean_seconds','median_seconds','timing_scope','hardware']},
             'annotation_complete_confirmed':data.get('annotation_complete_confirmed',False),
             'metric_reference':'Dataset-provided reference boxes; may be incomplete',
             'proposal_limits':{'score_floor':inf['config']['score_floor'],'max_per_image':inf['config']['max_detections']}}
    summary['timing'].update(inference_workers=inf.get('inference_workers',1),wall_seconds=inf.get('wall_seconds'))
    write_json(folder/'final_metrics.json',summary)
    if role=='test':
        coverage=export_target_boxes(pred,records,threshold,folder/'target_boxes.csv')
        write_json(folder/'target_box_availability.json',coverage)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(5,3.5))
        ax.step(zero['recall_curve'],zero['precision_curve'],where='post',label=f'AP@0.5 = {zero["ap_at_iou"]:.4f}')
        ax.scatter([calibrated['recall']],[calibrated['precision']],label='Development-selected threshold',zorder=3)
        ax.set(xlabel='Reference-box recall',ylabel='Reference-box precision',xlim=(0,1),ylim=(0,1),title=('SYNTHETIC software check' if data.get('dataset_kind')=='synthetic' else 'Final held-out camera groups'))
        ax.legend();fig.tight_layout();fig.savefig(folder/'precision_recall.png',dpi=180);plt.close(fig)
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True);parser.add_argument('--image-root',required=True)
    parser.add_argument('--history',nargs='+',required=True,help='All historical real-data inference.json files')
    parser.add_argument('--config',default='configs/kaggle_final.json')
    parser.add_argument('--output',default='outputs/final')
    parser.add_argument('--stage',choices=['prepare','train','development','test','all'],default='all')
    args=parser.parse_args(argv);output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    protocol=prepare(args,output)
    for role,sha in protocol['partition_sha256'].items():
        if digest(output/f'{role}_manifest.json')!=sha:raise ValueError('Frozen partition was edited')
    cfg=config_from(output/'config.json');model=output/'fit'/'model.joblib'
    print(json.dumps(protocol['counts']),flush=True)
    if args.stage=='prepare':return
    if args.stage in ['train','all']:
        if model.exists():raise FileExistsError('Training model already exists. Resume with --stage development or test.')
        train(output/'development_manifest.json',args.image_root,output/'fit',cfg)
    if args.stage in ['development','all']:
        if (output/'threshold.json').exists():raise FileExistsError('Threshold already frozen. Resume with --stage test.')
        predict(output/'development_manifest.json',args.image_root,model,output/'development')
        dev=[r for r in read_json(output/'development_manifest.json')['images'] if r['split']=='val']
        threshold,f1=select_threshold(dev,load_predictions(output/'development'))
        print(f'Development-selected threshold: {threshold:.6f}; development F1: {f1:.6f}',flush=True)
        write_json(output/'threshold.json',{'threshold':threshold,'development_f1':f1,
                   'model_sha256':digest(model),'development_predictions_sha256':digest(output/'development'/'predictions.csv'),
                   'source_partition':'development only','rule':protocol['threshold_rule']})
        evaluate_partition(output,'development',threshold)
    if args.stage in ['test','all']:
        calibration=read_json(output/'threshold.json')
        if calibration['model_sha256']!=digest(model):raise ValueError('Model changed after calibration')
        if (output/'test'/'final_metrics.json').exists():raise FileExistsError('Final test already completed. Do not retune on this test.')
        artifact=joblib.load(model)
        artifact['config']['score_threshold']=calibration['threshold']
        artifact['calibration']=calibration
        calibrated_model=output/'model_calibrated.joblib';joblib.dump(artifact,calibrated_model)
        predict(output/'test_manifest.json',args.image_root,calibrated_model,output/'test')
        summary=evaluate_partition(output,'test',calibration['threshold'])
        write_json(output/'final_summary.json',{'protocol':protocol,'development':read_json(output/'development'/'final_metrics.json'),
                   'test':summary,'python':platform.python_version(),'model_sha256':digest(calibrated_model),
                   'integration_completed':False})
        print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
