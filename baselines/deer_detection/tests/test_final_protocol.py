import csv
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from ohdeer.final_protocol import partition_records, select_threshold, export_target_boxes, prepare, digest
from ohdeer.pipeline import config_from
from ohdeer.data import write_json


class FinalProtocolTest(unittest.TestCase):
    def data(self):
        def row(key,group,split):
            return dict(image_id=key,path=key+'.jpg',group_id=group,split=split,
                        sha256=key,width=20,height=20,boxes=[[0,0,10,10]])
        return {'images':[row('fit','a','train'),row('old','b','val'),
                          row('same_camera','b','val'),row('new','c','val')]}

    def test_whole_historical_camera_stays_out_of_test(self):
        result=partition_records(self.data(),{'old'})
        self.assertEqual({r['image_id'] for r in result['development']},{'old','same_camera'})
        self.assertEqual([r['image_id'] for r in result['test']],['new'])

    def test_cross_partition_hash_and_camera_leakage_rejected(self):
        for field in ['sha256','group_id']:
            data=self.data();data['images'][-1][field]=data['images'][0][field]
            with self.assertRaises(ValueError):partition_records(data,{'old'})

    def test_missing_historical_ids_and_empty_partition_rejected(self):
        with self.assertRaises(ValueError):partition_records(self.data(),set())
        with self.assertRaises(ValueError):partition_records(self.data(),{'not_known'})
        with self.assertRaises(ValueError):partition_records(self.data(),{'old'},bad_ids={'new'})

    def test_threshold_respects_equal_score_ties(self):
        records=[dict(image_id='x',boxes=[[0,0,10,10]])]
        predictions=[dict(image_id='x',xmin=0,ymin=0,xmax=10,ymax=10,score=.2),
                     dict(image_id='x',xmin=12,ymin=12,xmax=20,ymax=20,score=.2)]
        threshold,f1=select_threshold(records,predictions)
        self.assertEqual(threshold,.2)
        self.assertAlmostEqual(f1,2/3)

    def test_no_positive_development_predictions_uses_zero(self):
        self.assertEqual(select_threshold([dict(image_id='x',boxes=[[0,0,10,10]])],[]),(0.,0.))

    def test_frozen_config_allows_whitespace_but_rejects_retuning(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);manifest=root/'manifest.json';source=root/'source.json'
            write_json(manifest,{'schema_version':1,'images':[]})
            source.write_text('{}')
            cfg=config_from(source);cfg.update(max_train_images=None,max_val_images=None,hard_negative_rounds=0)
            write_json(root/'config.json',cfg)
            write_json(root/'protocol.json',{'source_manifest_sha256':digest(manifest)})
            args=SimpleNamespace(manifest=manifest,config=source)
            source.write_text('{  }\n')
            self.assertEqual(prepare(args,root)['source_manifest_sha256'],digest(manifest))
            write_json(source,{'svm_c':.9})
            with self.assertRaises(ValueError):prepare(args,root)

    def test_export_uses_score_not_reference_overlap(self):
        records=[dict(image_id='x',path='x.jpg',width=20,height=20,boxes=[[0,0,10,10]]),
                 dict(image_id='missing',path='missing.jpg',width=20,height=20,boxes=[])]
        predictions=[dict(image_id='x',xmin=0,ymin=0,xmax=10,ymax=10,score=.1),
                     dict(image_id='x',xmin=12,ymin=12,xmax=20,ymax=20,score=.8)]
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'boxes.csv'
            availability=export_target_boxes(predictions,records,0,path)
            with path.open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(float(rows[0]['x1']),12.)
            self.assertEqual(availability['availability'],.5)


if __name__=='__main__':unittest.main()
