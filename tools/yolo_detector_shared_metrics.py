"""Score the YOLO11s deer detector with the Haar detector's own metric code.

Ultralytics reports mAP50 with its own interpolation, and precision/recall at
the confidence that maximizes F1. The Haar + SVM pipeline (baselines/
deer_detection) reports all-points interpolated AP@0.5 with one-to-one matching,
and precision/recall at a fixed score threshold. To compare the two detectors
on equal terms, this script runs the YOLO detector on the same 748 test images
and passes its boxes to ohdeer.pipeline.detection_metrics unchanged.

Boxes: every detection with confidence >= 0.001, at most 100 per image (the Haar
config's max_detections), converted to pixel xyxy on the original photo.
Precision/recall are reported at confidence 0.25 (the Ultralytics default) and
0.5; AP does not depend on the threshold.

Output: output/experiments/yolo_detector_ohdeer_metrics.json
Usage:  python tools/yolo_detector_shared_metrics.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baselines" / "deer_detection"))

from ohdeer.pipeline import detection_metrics  # noqa: E402

OUT = ROOT / "output"
MANIFEST = OUT / "team/detection/tune/final_split/manifest.json"  # "val" = our test split
WEIGHTS = OUT / "runs/det_yolo11s_deer/weights/best.pt"


def main() -> None:
    from ultralytics import YOLO

    records = [r for r in json.loads(MANIFEST.read_text())["images"] if r["split"] == "val"]
    model = YOLO(str(WEIGHTS))
    preds = []
    for i in range(0, len(records), 64):
        batch = records[i:i + 64]
        files = [str(OUT / "det1/images/test" / r["image_id"]) for r in batch]
        for r, res in zip(batch, model.predict(files, imgsz=640, conf=0.001, max_det=100,
                                               verbose=False)):
            for (x1, y1, x2, y2), c in zip(res.boxes.xyxyn.tolist(), res.boxes.conf.tolist()):
                preds.append({"image_id": r["image_id"], "xmin": x1 * r["width"],
                              "ymin": y1 * r["height"], "xmax": x2 * r["width"],
                              "ymax": y2 * r["height"], "score": c})
    out = {}
    for thr in (0.25, 0.5):
        m = detection_metrics(records, preds, iou_threshold=0.5, score_threshold=thr)
        out[f"conf_{thr}"] = {k: v for k, v in m.items()
                             if k not in ("precision_curve", "recall_curve")}
    path = OUT / "experiments" / "yolo_detector_ohdeer_metrics.json"
    path.write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, {x: round(v[x], 4) if isinstance(v[x], float) else v[x]
                  for x in ("ap_at_iou", "precision", "recall", "f1", "true_positive",
                            "false_positive", "false_negative")})
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
