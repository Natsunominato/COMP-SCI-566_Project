#!/usr/bin/env python3
"""CS 566: evaluate bounding-box perturbations using the EXISTING crop ResNet18.

This is a real inference experiment requiring original photos and a trained .pt.
No training is performed. Test filenames are frozen in test_732.csv. Results
must NEVER be called actual until inference succeeds on those photos/weights.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

from predict_age import AgeClassifier

CONDITIONS = ('gt', 'pad10', 'pad20', 'shrink10', 'left10', 'right10', 'up10', 'down10')
LABELS = ('ADULT', 'YOUNG')


def load_csv(path: Path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def box_from_row(row, image_size):
    """MATCH original training/predict_age: normalized xywh -> rounded/clamped pixel xyxy."""
    W, H = image_size
    x, y, w, h = [float(row[k]) for k in ('bbox_origin_x','bbox_origin_y','bbox_width','bbox_height')]
    a, b, c, d = round(x*W), round(y*H), round((x+w)*W), round((y+h)*H)
    a, b = min(max(0,a), W-1), min(max(0,b), H-1)
    c, d = min(max(a+1,c),W), min(max(b+1,d),H)
    return (a,b,c,d)


def altered_box(gt, image_size, condition):
    """Pad percent is on EACH side; shift percent is of original box size.

    Coordinates are clipped to image bounds; clipping is reported through IoU.
    """
    if condition not in CONDITIONS:
        raise ValueError(condition)
    if condition == 'gt':
        return gt
    W, H = image_size
    x1,y1,x2,y2 = gt
    cx,cy = (x1+x2)/2, (y1+y2)/2
    w,h = x2-x1,y2-y1
    if condition == 'pad10':
        nw,nh = w*1.2,h*1.2
    elif condition == 'pad20':
        nw,nh = w*1.4,h*1.4
    elif condition == 'shrink10':
        nw,nh = w*.9,h*.9
    else:
        nw,nh = w,h
        if condition == 'left10': cx -= .1*w
        if condition == 'right10': cx += .1*w
        if condition == 'up10': cy -= .1*h
        if condition == 'down10': cy += .1*h
    a,b,c,d = round(cx-nw/2),round(cy-nh/2),round(cx+nw/2),round(cy+nh/2)
    a,b = min(max(0,a),W-1),min(max(0,b),H-1)
    c,d = min(max(a+1,c),W),min(max(b+1,d),H)
    return (a,b,c,d)


def box_iou(a,b):
    x1,y1 = max(a[0],b[0]),max(a[1],b[1]);x2,y2 = min(a[2],b[2]),min(a[3],b[3])
    i = max(0,x2-x1)*max(0,y2-y1)
    s1=(a[2]-a[0])*(a[3]-a[1]);s2=(b[2]-b[0])*(b[3]-b[1])
    return i/(s1+s2-i) if s1+s2-i else 0.0


def image_index(root):
    ix = {}
    for p in root.rglob('*'):
        if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png'):
            k = p.name.lower()
            if k in ix:
                raise ValueError(f'Ambiguous duplicate filename {p.name}: {ix[k]} and {p}')
            ix[k]=p
    return ix


def summarize(rows, condition):
    y=np.array([x['truth'] for x in rows]);p=np.array([x['prediction'] for x in rows])
    return dict(condition=condition,n=len(rows),
        accuracy=float(accuracy_score(y,p)),
        macro_f1=float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),
        young_precision=float(precision_score(y,p,pos_label='YOUNG',zero_division=0)),
        young_recall=float(recall_score(y,p,pos_label='YOUNG',zero_division=0)),
        young_f1=float(f1_score(y,p,pos_label='YOUNG',zero_division=0)),
        mean_gt_iou=float(np.mean([x['box_iou_gt'] for x in rows])),
        confusion_matrix=confusion_matrix(y,p,labels=LABELS).tolist())


def save_csv(path, rows, columns=None):
    if columns is None:columns=list(rows[0])
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)


def plot_results(metrics, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=[r['condition'] for r in metrics]
    for metric,filename,title in (('macro_f1','macro_f1_by_box_perturbation.png','Age Macro-F1'),
                                  ('young_recall','young_recall_by_box_perturbation.png','Young recall')):
        fig,ax=plt.subplots(figsize=(9,4.7))
        vals=[r[metric] for r in metrics]
        ax.bar(names,vals)
        ax.axhline(vals[0],linestyle='--',linewidth=1, label='Unmodified GT crop')
        ax.set_ylim(0,1)
        ax.set_ylabel(metric.replace('_',' ').title());ax.set_title(title)
        ax.tick_params(axis='x',rotation=30)
        for x,v in enumerate(vals):ax.text(x,min(v+.018,.98),f'{v:.3f}',ha='center',fontsize=9)
        ax.legend();fig.tight_layout();fig.savefig(out/filename,dpi=170);plt.close(fig)


def make_report(metrics,paired,out,source):
    base=metrics[0]
    lines=['# CS 566 — Bounding-box perturbation (actual inference results)','',
           f'- Test examples: **{base["n"]}** (fixed original image-level test list)',
           f'- Crop checkpoint: `{source}`',
           '- Same frozen crop-trained ResNet18 checkpoint for every condition; **no retraining**.',
           '- The GT condition uses the exact box rounding and 224×224 preprocessing from the original project.',
           '- `pad10` adds 10% of GT width/height on *each* side (total +20% per dimension); `pad20` adds 20% each side.',
           '- `shrink10` reduces original width/height by 10%; directional shifts move the box center by 10% of the corresponding GT dimension.',
           '- Boxes are clipped to image bounds. Test set is the *original image-level split*, not held-out camera locations.',
           '', '| Input box | Macro-F1 | ΔF1 vs GT | Young recall | Δrecall vs GT | Mean IoU | Fix / Harm vs GT |',
           '|---|---:|---:|---:|---:|---:|---|']
    for r in metrics:
        v=paired[r['condition']]
        lines.append(f'| {r["condition"]} | {r["macro_f1"]:.4f} | {r["macro_f1"]-base["macro_f1"]:+.4f} | {r["young_recall"]:.4f} | {r["young_recall"]-base["young_recall"]:+.4f} | {r["mean_gt_iou"]:.3f} | {v["fixes"]} / {v["harms"]} |')
    lines += ['', '## Interpretation',
       'Use the per-condition changes to assess sensitivity to inaccurate detector boxes. This is **simulated localization error**, not a measured YOLO/MegaDetector pipeline.',
       'Do not infer statistical significance from small deltas without a corresponding uncertainty analysis.',
       'Report Young recall alongside overall accuracy and macro-F1; adult/young are imbalanced.',
       'Because image scale, occlusion, and context change with the box, the experiment does not isolate background information alone.',
       '', '## Provenance',
       'This report was generated automatically from raw JPEGs and saved ResNet18 checkpoint. No synthetic scores were used.']
    (out/'EXPERIMENT_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(args):
    for p,desc in [(args.images,'Image root'),(args.checkpoint,'Checkpoint'),(args.csv,'Annotation CSV'),(args.test_list,'Test list')]:
        if not p.exists():raise FileNotFoundError(f'{desc} NOT FOUND: {p}. See README_CN.md')
    test=load_csv(args.test_list)
    if not test:raise ValueError('Test list is empty')
    if args.expected_count>0 and len(test)!=args.expected_count:
        raise ValueError(f'Expected {args.expected_count} fixed test samples; test list has {len(test)}. Do not accidentally use another split.')
    filenames=[r['filename'] for r in test]
    if len(filenames)!=len(set(filenames)):raise ValueError('Duplicate filenames in test list')
    ann={r['filename']:r for r in load_csv(args.csv)}
    if any(n not in ann for n in filenames):
        raise ValueError(f'Images not in annotations: {[n for n in filenames if n not in ann][:5]}')
    for r in test:
        if ann[r['filename']]['age_status'].upper()!=r['age_status'].upper():
            raise ValueError(f'Label mismatch in {r["filename"]}')
    idx=image_index(args.images)
    missing=[n for n in filenames if n.lower() not in idx]
    if missing:raise FileNotFoundError(f'Missing {len(missing)} of {len(test)} raw images under {args.images}. First missing: {missing[:5]}')
    if args.device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
    else:device=args.device
    clf=AgeClassifier(args.checkpoint,device=device)
    print('Verified test:',len(test),'images; labels:',dict(Counter(r['age_status'] for r in test)))
    print('Using',device,'with crop ResNet18 checkpoint',args.checkpoint)
    conditions=args.conditions
    args.out.mkdir(parents=True,exist_ok=True)
    predictions=[]
    for start in range(0,len(test),args.batch_size):
        rows=test[start:start+args.batch_size]
        batch={name:[] for name in conditions}
        info=[]
        for row in rows:
            name=row['filename']; ar=ann[name]
            with Image.open(idx[name.lower()]) as im:
                img=im.convert('RGB')
                gt=box_from_row(ar,img.size)
                per={}
                for cond in conditions:
                    box=altered_box(gt,img.size,cond)
                    batch[cond].append(clf.transform(img.crop(box)))
                    per[cond]=(box,box_iou(gt,box))
                info.append((name,row['age_status'].upper(),gt,per))
        for cond in conditions:
            with torch.inference_mode():
                # No gradients and no model changes: scores for identical checkpoint across conditions.
                logits=clf.model(torch.stack(batch[cond]).to(clf.device))
                scores=torch.softmax(logits,dim=1)[:,1].cpu().numpy()
            for (name,truth,gt,per),prob in zip(info,scores):
                box,iou=per[cond]
                predictions.append(dict(filename=name,truth=truth,condition=cond,
                    prediction='YOUNG' if prob>0.5 else 'ADULT',
                    young_score=float(prob),box_iou_gt=round(iou,6),
                    gt_box=','.join(map(str,gt)),modified_box=','.join(map(str,box))))
        print(f'Evaluated {min(start+len(rows),len(test))}/{len(test)} images ({len(conditions)} conditions)')
    save_csv(args.out/'per_image_predictions.csv',predictions)
    # Check that the GT condition reproduces the ORIGINAL saved crop predictions.
    # A mismatch signals wrong checkpoint, preprocessing, or source photos.
    check=None
    if args.reference_predictions.is_file():
        old=load_csv(args.reference_predictions)
        expected={r['filename']:r['crop_prediction'].upper() for r in old}
        actual={r['filename']:r['prediction'] for r in predictions if r['condition']=='gt'}
        missing_ref=set(actual)-set(expected)
        mismatched=[k for k in actual if k in expected and actual[k]!=expected[k]]
        check={'old_reference_rows':len(expected),'matched_gt_images':len(actual),
               'missing_reference_images':len(missing_ref),'mismatches':len(mismatched),
               'first_mismatches':mismatched[:15],'consistent':len(mismatched)==0 and not missing_ref}
        (args.out/'checkpoint_consistency.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
        if not check['consistent']:
            print('WARNING: GT crop does NOT reproduce saved original test predictions.')
            print('  Disagreements:',len(mismatched),' /',len(actual),'; check correct .pt and image preprocessing before publishing.')
        else:
            print('PASS: 100% of GT predictions reproduce original saved 732-image results.')
    by={c:[r for r in predictions if r['condition']==c] for c in conditions}
    base_correct={r['filename']:r['prediction']==r['truth'] for r in by['gt']}
    paired={}
    for cond in conditions:
        pa={r['filename']:r['prediction']==r['truth'] for r in by[cond]}
        paired[cond]={'fixes':sum((not base_correct[k]) and pa[k] for k in pa),
                      'harms':sum(base_correct[k] and (not pa[k]) for k in pa)}
    metrics=[summarize(by[c],c) for c in conditions]
    for r in metrics:
        r.update(paired[r['condition']]);r['delta_macro_f1']=r['macro_f1']-metrics[0]['macro_f1']
        r['delta_young_recall']=r['young_recall']-metrics[0]['young_recall']
    (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    save_csv(args.out/'summary.csv',metrics,
             ['condition','n','accuracy','macro_f1','delta_macro_f1','young_precision','young_recall','delta_young_recall','young_f1','mean_gt_iou','fixes','harms'])
    plot_results(metrics,args.out)
    make_report(metrics,paired,args.out,str(args.checkpoint))
    if check is not None:
        msg='**Checkpoint consistency check:** '+('PASS (matches all original GT predictions).' if check['consistent'] else 'WARNING: GT predictions do not reproduce the archived original model; do not present these results as the original 732-image ResNet18 until resolved.')
        report=args.out/'EXPERIMENT_REPORT.md'
        report.write_text(msg+'\n\n'+report.read_text(encoding='utf-8'),encoding='utf-8')
    print('\nCompleted. Saved to:',args.out)
    for r in metrics:print(f'{r["condition"]:<10} macroF1={r["macro_f1"]:.4f} YoungRecall={r["young_recall"]:.4f} MeanIoU={r["mean_gt_iou"]:.3f}')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images',type=Path,default=Path('snapshot-wi-oh-deer'),help='Root folder containing original deer JPG photos (recursive)')
    ap.add_argument('--checkpoint',type=Path,default=Path('age_output_clean/age_resnet18_crop.pt'))
    ap.add_argument('--csv',type=Path,default=Path('Snapshot_WI-Oh_Deer_data-v2_clean.csv'))
    ap.add_argument('--test-list',type=Path,default=Path('test_732.csv'))
    ap.add_argument('--reference-predictions',type=Path,default=Path('reference_paired_predictions_732.csv'),help='Archived old per-image results to confirm correct checkpoint; optional')
    ap.add_argument('--out',type=Path,default=Path('bbox_perturbation_results'))
    ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    ap.add_argument('--expected-count',type=int,default=732,help='Guard against wrong test split; 0 only for synthetic code tests')
    ap.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=list(CONDITIONS))
    args=ap.parse_args()
    if args.batch_size<1:ap.error('batch-size must be positive')
    if 'gt' not in args.conditions:ap.error('gt condition is required as the paired comparison baseline')
    args.conditions=['gt']+[x for x in args.conditions if x!='gt']
    if len(args.conditions)!=len(set(args.conditions)):ap.error('Conditions may not repeat')
    run(args)
if __name__=='__main__':main()
