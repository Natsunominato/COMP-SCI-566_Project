"""Build quantitative result artifacts from completed, frozen experiment outputs."""
from pathlib import Path
from collections import defaultdict
import argparse
import csv
import sys
import subprocess
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ohdeer.data import read_json,write_json,image_path
from ohdeer.geometry import iou
from ohdeer.pipeline import detection_metrics
from ohdeer.final_protocol import load_predictions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-output',default='outputs/final')
    parser.add_argument('--image-root',required=True)
    parser.add_argument('--published-output',default='results/final')
    args=parser.parse_args();root=Path(args.final_output);published=Path(args.published_output)
    published.mkdir(parents=True,exist_ok=True)
    summary=read_json(root/'final_summary.json');test=summary['test'];protocol=summary['protocol']
    if test.get('dataset_kind')!='real':raise ValueError('Final report artifacts require completed real-data results')
    interface=read_json(root/'age_interface_validation.json') if (root/'age_interface_validation.json').exists() else None
    if not (root/'serial_benchmark.json').exists():
        subprocess.run([sys.executable,str(Path(__file__).with_name('benchmark_latency.py')),'--final-output',str(root),'--image-root',args.image_root],check=True)
    if not (root/'test'/'error_analysis.json').exists():
        subprocess.run([sys.executable,str(Path(__file__).with_name('analyze_errors.py')),'--manifest',str(root/'test_manifest.json'),'--image-root',args.image_root,'--results',str(root/'test')],check=True)
    serial=read_json(root/'serial_benchmark.json')
    reported_time=serial if serial else test['timing']
    records=[r for r in read_json(root/'test_manifest.json')['images'] if r['split']=='val']
    predictions=load_predictions(root/'test');threshold=summary['test']['threshold']
    if interface is None:
        by_name={Path(r['path']).name:r for r in records}
        with (root/'test'/'target_boxes.csv').open(newline='',encoding='utf-8') as f:
            reader=csv.DictReader(f)
            if not {'filename','x1','y1','x2','y2'}.issubset(reader.fieldnames or []):raise ValueError('Target CSV schema mismatch')
            target_rows=list(reader)
        matched=sum(bool((iou([r[k] for k in ['x1','y1','x2','y2']],by_name[r['filename']]['boxes'])>=.5).any()) for r in target_rows)
        interface=dict(age_adapter_csv_parse_passed=False,csv_schema_valid=True,boxes=len(target_rows),
                       test_images=len(records),selected_boxes_reference_matched=matched,
                       selected_box_reference_recall=matched/len(records),availability=len(target_rows)/len(records),
                       classifier_inference_executed=False,note='Local schema validation only; external parser not executed for this run.')
        write_json(root/'age_interface_validation.json',interface)
    metrics=detection_metrics(records,predictions,.5,threshold)
    for key in ['true_positive','false_positive','false_negative','precision','recall','f1','ap_at_iou']:
        if metrics[key]!=test['at_development_threshold'][key]:raise ValueError('Saved metrics mismatch')
    grouped=defaultdict(list)
    for p in predictions:grouped[p['image_id']].append(p)
    per_image=[]
    for r in records:
        visible=[p for p in grouped[r['image_id']] if float(p['score'])>=threshold]
        per=detection_metrics([r],visible,.5,threshold)
        max_overlap=max((float(np.max(iou([p[k] for k in ['xmin','ymin','xmax','ymax']],r['boxes']))) for p in visible),default=0.)
        per_image.append(dict(image_id=r['image_id'],camera_id=r['group_id'],predictions=len(visible),
                              tp=per['true_positive'],fp=per['false_positive'],fn=per['false_negative'],
                              best_reference_iou=max_overlap))
    with (root/'test'/'operating_errors_by_image.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(per_image[0]));writer.writeheader();writer.writerows(per_image)
    size_rows=[]
    for label,lower,upper in [('small',0.,.1),('medium',.1,.3),('large',.3,1.000001)]:
        subset=[r for r in records if lower<=sum((b[2]-b[0])*(b[3]-b[1]) for b in r['boxes'])/(r['width']*r['height'])<upper]
        if not subset:continue
        ids={r['image_id'] for r in subset}
        m=detection_metrics(subset,[p for p in predictions if p['image_id'] in ids],.5,threshold)
        size_rows.append(dict(size_group=label,images=len(subset),reference_boxes=m['ground_truth_deer'],
                              true_positive=m['true_positive'],false_positive=m['false_positive'],
                              recall=m['recall'],precision=m['precision']))
    with (published/'box_size_breakdown.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(size_rows[0]));writer.writeheader();writer.writerows(size_rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    # Pick the first matching example in saved inference order, without changing metrics.
    order=read_json(root/'test'/'inference.json')['image_ids'];lookup={r['image_id']:r for r in records}
    errors={r['image_id']:r for r in per_image}
    chosen=[]
    for name,condition in [('Matched reference and extra detections',lambda e:e['tp']>0),('Missed detection',lambda e:e['fn']>0 and e['predictions']==0)]:
        key=next((key for key in order if condition(errors[key])),None)
        if key:chosen.append((name,key))
    if chosen:
        fig,axes=plt.subplots(1,len(chosen),figsize=(10,4),squeeze=False)
        for ax,(title,key) in zip(axes[0],chosen):
            r=lookup[key]
            with Image.open(image_path(args.image_root,r['path'])) as image:ax.imshow(image.convert('RGB'))
            for box in r['boxes']:
                x1,y1,x2,y2=box;ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor='lime',linewidth=2))
            for p in grouped[key]:
                if float(p['score'])>=threshold:
                    x1,y1,x2,y2=[float(p[k]) for k in ['xmin','ymin','xmax','ymax']]
                    ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor='red',linewidth=2))
            ax.set_title(title);ax.axis('off')
        fig.tight_layout();fig.savefig(root/'test'/'qualitative_examples.png',dpi=180,bbox_inches='tight');plt.close(fig)
        write_json(root/'test'/'qualitative_example_ids.json',{'selection':'First eligible example in saved inference order',
                   'examples':[{'type':title,'image_id':key} for title,key in chosen]})
    # Publish quantitative figures only; original and annotated dataset photos remain local.
    fig,ax=plt.subplots(figsize=(5.2,3.5))
    ax.step(metrics['recall_curve'],metrics['precision_curve'],where='post',label=f'AP@0.5 = {metrics["ap_at_iou"]:.4f}')
    ax.scatter([metrics['recall']],[metrics['precision']],label='Development-selected threshold',zorder=3)
    ax.set(xlabel='Reference-box recall',ylabel='Reference-box precision',xlim=(0,1),ylim=(0,1),title='Held-out camera test')
    ax.legend();fig.tight_layout();fig.savefig(published/'precision_recall.png',dpi=180);plt.close(fig)
    z=test['at_zero'];c=test['at_development_threshold'];names=['Precision','Recall','F1']
    fig,ax=plt.subplots(figsize=(5.2,3.5));x=np.arange(3)
    ax.bar(x-.18,[z[k] for k in ['precision','recall','f1']],.36,label='Score threshold 0')
    ax.bar(x+.18,[c[k] for k in ['precision','recall','f1']],.36,label='Development-selected threshold')
    ax.set(xticks=x,xticklabels=names,ylim=(0,1),ylabel='Score',title='Frozen operating points on the same test')
    ax.legend();fig.tight_layout();fig.savefig(published/'operating_points.png',dpi=180);plt.close(fig)
    training=read_json(root/'fit'/'training.json')
    oracle=read_json(root/'test'/'error_analysis.json') if (root/'test'/'error_analysis.json').exists() else None
    safe={'classifier_interface_check':interface,'test_error_analysis':oracle,'training_samples':training['initial_samples'],'training_seconds':training['training_seconds'],'experiment':'Classical deer detection final component experiment','dataset_kind':'real',
          'partition_counts':protocol['counts'],'camera_counts':protocol['camera_counts'],
          'excluded_image_ids':[x['image_id'] for x in protocol['excluded_images']],
          'test':{k:test[k] for k in ['at_zero','at_development_threshold','threshold','annotation_complete_confirmed','metric_reference','proposal_limits']},
          'development':summary['development']['at_development_threshold'],
          'serial_benchmark':serial,'mean_seconds_per_test_image':test['timing']['mean_seconds'],
          'median_seconds_per_test_image':test['timing']['median_seconds'],
          'hardware':test['timing']['hardware'],'python':summary['python'],
          'integration_completed':False,'test_policy':protocol['test_policy'],
          'limitation':protocol['limitation']}
    write_json(published/'metrics.json',safe)
    with (published/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['operating_point','images','true_positive','false_positive','false_negative','precision','recall','f1','ap_at_iou','operating_score_threshold']
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        for label,row in [('score_zero',z),('development_selected',c)]:writer.writerow(dict(row,operating_point=label))
    if (root/'comparison'/'summary.json').exists():
        rows=read_json(root/'comparison'/'summary.json')
        write_json(published/'historical_model_comparison.json',rows)
    (published/'README.md').write_text('# Final component results\n\nmetrics.json and metrics.csv contain measured held-out results. The PNG files\ncontain quantitative plots only. See ../../docs/METHOD.md and ../../README.md\nfor methods, partition provenance, limitations and integration status. Raw\nimages, model weights and per-image outputs remain local under outputs/final.\n\n![Precision-recall curve on the held-out camera test](precision_recall.png)\n\n![Frozen operating points on the same held-out test](operating_points.png)\n\nBoth operating points share the same saved ranking and AP. The threshold was\nselected using development data, not this test. SVM scores are margins, not\nprobabilities. Historical model comparisons use the same final test images.\n',encoding='utf-8')
    print('Saved quantitative figures, metric tables and local error examples.')


if __name__=='__main__':main()
