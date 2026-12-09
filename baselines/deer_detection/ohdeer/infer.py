"""Run a trusted local detector on images without requiring labels or a split manifest."""
from pathlib import Path
import argparse
import csv
import json
import time
import joblib
import numpy as np
from PIL import Image, ImageDraw
from .data import load_image, write_json
from .pipeline import scan
from .final_protocol import export_target_boxes, digest


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True,help='Only load a joblib model you generated or trust')
    parser.add_argument('--images',required=True,help='One image or a directory searched recursively')
    parser.add_argument('--output',required=True)
    parser.add_argument('--max-images',type=int,default=None)
    args=parser.parse_args(argv)
    if args.max_images is not None and args.max_images<1:parser.error('--max-images must be positive')
    artifact=joblib.load(args.model)
    root=Path(args.images);output=Path(args.output)
    if output.exists() and any(output.iterdir()):raise FileExistsError('Use a new or empty output directory')
    paths=[root] if root.is_file() else sorted(p for p in root.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png'))
    if args.max_images:paths=paths[:args.max_images]
    if not paths:raise ValueError('No supported images found')
    if len({p.name for p in paths})!=len(paths):raise ValueError('Duplicate basenames would make the classifier CSV ambiguous')
    output.mkdir(parents=True,exist_ok=True)
    cfg=artifact['config'];records=[];predictions=[];times=[]
    for index,path in enumerate(paths):
        start=time.perf_counter()
        gray,scale=load_image(path,cfg['max_side'])
        boxes,scores,count=scan(gray,artifact['svm'],artifact['feature_spec'],cfg)
        boxes=boxes/np.array([*scale,*scale])
        elapsed=time.perf_counter()-start;times.append(elapsed)
        with Image.open(path) as image:
            width,height=image.size
            records.append(dict(image_id=path.name,path=path.name,width=width,height=height))
            for box,score in zip(boxes,scores):
                if score>=cfg['score_threshold']:
                    predictions.append(dict(image_id=path.name,xmin=float(box[0]),ymin=float(box[1]),
                                            xmax=float(box[2]),ymax=float(box[3]),score=float(score)))
            if index<12:
                image=image.convert('RGB');draw=ImageDraw.Draw(image)
                for box,score in zip(boxes,scores):
                    if score>=cfg['score_threshold']:
                        draw.rectangle(tuple(box),outline='red',width=3)
                        draw.text(tuple(box[:2]),f'{score:.3f}',fill='red')
                image.thumbnail((1280,1280));image.save(output/f'prediction_{index:02}.jpg')
        print(f'Inference: {index+1}/{len(paths)}, {count} windows, {elapsed:.3f}s',flush=True)
    with (output/'detections.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['image_id','xmin','ymin','xmax','ymax','score'])
        writer.writeheader();writer.writerows(predictions)
    availability=export_target_boxes(predictions,records,cfg['score_threshold'],output/'target_boxes.csv')
    write_json(output/'inference_summary.json',dict(images=len(paths),detections=len(predictions),
               score_threshold=cfg['score_threshold'],model_sha256=digest(args.model),
               mean_seconds=float(np.mean(times)),median_seconds=float(np.median(times)),
               target_box_availability=availability,
               note='Unlabeled inference only. No accuracy, recall or AP is computed.'))
    print(json.dumps(availability,indent=2))


if __name__=='__main__':main()
