"""Detected-crop condition: localize the deer automatically, then classify.

The proposal's central comparison is full frame vs ground-truth (GT) crop vs
*detected* crop. This script supplies the third column for any detector:

  yolo   YOLO11s single-class "deer" detector trained here on the shared split
         (train images, val for checkpoint selection)
  haar   the classical Haar + linear SVM detector (baselines/deer_detection),
         run on the shared split; its predictions.csv is read as-is
  gt     the provided boxes (a check: this should reproduce the GT-crop score)

Per test image the highest-confidence box is used (no box -> full frame).
Crops are made exactly like the GT crops (10% margin, letterboxed square),
then classified by models trained on GT crops:
  - frozen DINOv2-B/448 + 3-class logistic head (vit_compare probe)
  - YOLO11-cls final seed ensembles (deer_classifier FINAL)
  - classical dense SIFT + Canny + linear SVM (classical_compare; same GT-crop
    codebook and val-selected SVM, re-fit deterministically)
Scores: Kaggle macro F1, per-task balanced accuracy, and F1 by IoU bin.

Usage:
  python deep_learning/detected_crops.py train-yolo
  python deep_learning/detected_crops.py evaluate --detector yolo
  python deep_learning/detected_crops.py evaluate --detector haar
  python deep_learning/detected_crops.py evaluate --detector gt
  python deep_learning/detected_crops.py evaluate --detector yolo --classifiers classical_sift+canny
  python deep_learning/detected_crops.py report
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / "baselines" / "classical_classification"))  # classical_compare

from deer_classifier import (DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, SPLITS,
                             _prepare_image, final_weights, photos_dir,
                             predict_probs)

COMP_CLASSES = ["ADULT_ANTLERED", "ADULT_ANTLERLESS", "YOUNG_ANTLERLESS"]
DET_W = 640  # detector training images: 640 x 480


def comp_labels(df):
    return (df.age_status.str.upper() + "_" + df.antler_status.str.upper()).to_numpy()


def iou_xywh(a, b) -> np.ndarray:
    """IoU of normalized top-left xywh boxes (arrays N x 4)."""
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = iw * ih
    return inter / (a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter + 1e-9)


# --------------------------------------------------------------------------- #
# YOLO11 single-class detector
# --------------------------------------------------------------------------- #
def _resize(job):
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    src, dst = job
    if Path(dst).exists():
        return
    im = Image.open(src).convert("RGB")
    im.resize((DET_W, round(im.size[1] * DET_W / im.size[0])),
              Image.BICUBIC).save(dst, quality=95)


def build_det_dataset(out_dir: Path) -> Path:
    root = out_dir / "det1"
    src = photos_dir(DEFAULT_DATA_DIR)
    jobs = []
    for split in SPLITS:
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for r in pd.read_csv(out_dir / f"{split}.csv").itertuples():
            jobs.append((str(src / r.filename), str(root / "images" / split / r.filename)))
            cx, cy = r.bbox_origin_x + r.bbox_width / 2, r.bbox_origin_y + r.bbox_height / 2
            (root / "labels" / split / f"{Path(r.filename).stem}.txt").write_text(
                f"0 {cx:.6f} {cy:.6f} {r.bbox_width:.6f} {r.bbox_height:.6f}\n")
    with ProcessPoolExecutor(8) as ex:
        list(ex.map(_resize, jobs, chunksize=32))
    yaml = root / "deer.yaml"
    # no `path:` key -> splits resolve relative to this file (user-agnostic)
    yaml.write_text("train: images/train\nval: images/val\ntest: images/test\n"
                    "names:\n  0: deer\n")
    return yaml


def train_yolo(out_dir: Path, model: str, epochs: int) -> None:
    from ultralytics import YOLO

    yaml = build_det_dataset(out_dir)
    YOLO(model).train(data=str(yaml), epochs=epochs, imgsz=640, batch=16,
                      workers=4, seed=0, deterministic=True, patience=20,
                      project=str(out_dir / "runs"), name="det_yolo11s_deer",
                      exist_ok=True, verbose=False)


def yolo_boxes(out_dir: Path, split: str = "test") -> pd.DataFrame:
    from ultralytics import YOLO

    model = YOLO(str(out_dir / "runs" / "det_yolo11s_deer" / "weights" / "best.pt"))
    df = pd.read_csv(out_dir / f"{split}.csv")
    files = [str(out_dir / "det1" / "images" / split / f) for f in df.filename]
    rows = []
    for i in range(0, len(files), 64):
        for f, r in zip(df.filename[i:i + 64],
                        model.predict(files[i:i + 64], imgsz=640, conf=0.001,
                                      verbose=False)):
            if len(r.boxes):
                j = int(r.boxes.conf.argmax())
                x1, y1, x2, y2 = r.boxes.xyxyn[j].tolist()
                rows.append((f, x1, y1, x2 - x1, y2 - y1, float(r.boxes.conf[j])))
            else:
                rows.append((f, np.nan, np.nan, np.nan, np.nan, np.nan))
    return pd.DataFrame(rows, columns=["filename", "x", "y", "w", "h", "score"])


HAAR_RUNS = {  # Haar+SVM runs whose eval split is our test split
    "haar": Path("team/detection/shared_final"),  # their kaggle_final config
    "haar_tuned": Path("team/detection/tune/final/neg128+side640+c0.1"),
    # separate experiment with the completeness guard turned off (see OVERRIDE.md)
    "haar_hardneg_override": Path("team/detection/tune/hardneg_override/final/hn1"),
}


def haar_boxes(out_dir: Path, run: str = "haar") -> pd.DataFrame:
    """Top-scoring Haar+SVM box per test image (pixel xyxy -> normalized xywh)."""
    from PIL import Image

    pred = pd.read_csv(out_dir / HAAR_RUNS[run] / "predictions.csv")
    pred = pred.sort_values("score", ascending=False).drop_duplicates("image_id")
    df = pd.read_csv(out_dir / "test.csv")
    W, H = Image.open(photos_dir(DEFAULT_DATA_DIR) / df.filename[0]).size
    m = df[["filename"]].merge(pred, left_on="filename", right_on="image_id", how="left")
    return pd.DataFrame({"filename": m.filename, "x": m.xmin / W, "y": m.ymin / H,
                         "w": (m.xmax - m.xmin) / W, "h": (m.ymax - m.ymin) / H,
                         "score": m.score})


def gt_boxes(out_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(out_dir / "test.csv")
    return pd.DataFrame({"filename": df.filename, "x": df.bbox_origin_x,
                         "y": df.bbox_origin_y, "w": df.bbox_width,
                         "h": df.bbox_height, "score": 1.0})


# --------------------------------------------------------------------------- #
# Crop + classify + score
# --------------------------------------------------------------------------- #
def make_crops(out_dir: Path, boxes: pd.DataFrame, name: str) -> list:
    img_dir = out_dir / "images" / f"detcrop_{name}"
    img_dir.mkdir(parents=True, exist_ok=True)
    src = photos_dir(DEFAULT_DATA_DIR)
    jobs = []
    for r in boxes.itertuples():
        has_box = not np.isnan(r.x)
        # no detection -> whole frame, letterboxed (the "full" input)
        jobs.append((str(src / r.filename), str(img_dir / r.filename),
                     "crop" if has_box else "full",
                     (r.x, r.y, r.w, r.h) if has_box else None, 0.10))
    with ProcessPoolExecutor(8) as ex:
        list(ex.map(_prepare_image, jobs, chunksize=16))
    return [j[1] for j in jobs]


def vit_probe_predict(out_dir: Path, files: list, spec: str = "dinov2_b448"):
    import torch

    from vit_compare import (ImageList, build_backbone, comp_labels as cl,
                             eval_transform, make_probe, split_table,
                             stacked_features)

    row = pd.read_csv(out_dir / "experiments" / "vit_probe3.csv").query("spec == @spec").iloc[0]
    cw = None if row.class_weight == "none" else row.class_weight
    X = stacked_features(spec, out_dir, 32, 4, SPLITS)
    clf = make_probe(float(row.C), cw).fit(X["train"], cl(split_table(out_dir, "train")))
    model, mean, std, _res = build_backbone(spec)
    model = model.cuda().eval()
    dl = torch.utils.data.DataLoader(ImageList(files, eval_transform(_res, mean, std)),
                                     batch_size=32, num_workers=4)
    feats = []
    with torch.no_grad():
        for x in dl:
            x = x.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                f = model(x).float() + model(torch.flip(x, dims=[3])).float()
            feats.append((f / 2).cpu().numpy())
    return clf.predict(np.concatenate(feats))


def yolo_cls_predict(out_dir: Path, files: list):
    na, pa = predict_probs(final_weights(out_dir, "age"), files, None)
    nn, pn = predict_probs(final_weights(out_dir, "antler"), files, None)
    return np.array([f"{na[a].upper()}_{nn[b].upper()}"
                     for a, b in zip(pa.argmax(1), pn.argmax(1))])


def classical_predict(out_dir: Path, files: list):
    """SIFT+Canny linear SVM fit on GT-crop train (selected on val), as in
    classical_compare.py; encodes the given crops with the same codebook."""
    from sklearn.metrics import f1_score

    from classical_compare import _encode, build_features, fit_select

    import joblib

    cache = out_dir / "classical" / "crop" / "svm_sift+canny_comp.joblib"
    if cache.exists():
        clf = joblib.load(cache)
    else:
        feats = build_features(out_dir, "crop", 4)  # cached train/val/test features
        X = {s: np.hstack(feats[s]) for s in SPLITS}
        y = {s: comp_labels(pd.read_csv(out_dir / f"{s}.csv")) for s in SPLITS}
        _, clf, _, _ = fit_select(X["train"], y["train"], X["val"], y["val"],
                                  lambda t, p: f1_score(t, p, labels=COMP_CLASSES,
                                                        average="macro", zero_division=0))
        joblib.dump(clf, cache)
    centers = np.load(out_dir / "classical" / "crop" / "codebook.npy")
    with ProcessPoolExecutor(4) as ex:
        enc = list(ex.map(_encode, [(f, centers) for f in files], chunksize=16))
    return clf.predict(np.hstack([np.stack([e[0] for e in enc]),
                                  np.stack([e[1] for e in enc])]))


CLASSIFIERS = {"vit_probe_dinov2_b448": vit_probe_predict,
               "yolo_cls_ensemble": yolo_cls_predict,
               "classical_sift+canny": classical_predict}


def evaluate(out_dir: Path, detector: str, classifiers=tuple(CLASSIFIERS)) -> None:
    from sklearn.metrics import balanced_accuracy_score, f1_score

    test = pd.read_csv(out_dir / "test.csv")
    boxes = (haar_boxes(out_dir, detector) if detector in HAAR_RUNS
             else {"yolo": yolo_boxes, "gt": gt_boxes}[detector](out_dir))
    assert list(boxes.filename) == list(test.filename)
    gt = test[["bbox_origin_x", "bbox_origin_y", "bbox_width", "bbox_height"]].to_numpy()
    iou = np.nan_to_num(iou_xywh(boxes[["x", "y", "w", "h"]].to_numpy(), gt), nan=0.0)
    iou_bin = pd.cut(iou, [-0.01, 0.0, 0.5, 0.75, 1.01],
                     labels=["no box / 0", "(0,0.5)", "[0.5,0.75)", ">=0.75"]).astype(str)
    files = make_crops(out_dir, boxes, detector)
    truth = comp_labels(test)
    rows = []
    for clf_name in classifiers:
        pred = CLASSIFIERS[clf_name](out_dir, files)
        pd.DataFrame({"filename": test.filename, "pred": pred}).to_csv(
            out_dir / "predictions" / f"{clf_name}_det-{detector}__test.csv", index=False)
        row = {"detector": detector, "classifier": clf_name,
               "boxes_found": int(boxes.x.notna().sum()),
               "mean_iou": round(float(iou.mean()), 4),
               "iou>=0.5": round(float((iou >= 0.5).mean()), 4),
               "comp_f1": round(f1_score(truth, pred, labels=COMP_CLASSES,
                                         average="macro", zero_division=0), 4)}
        for task, i in (("age", 0), ("antler", 1)):
            row[f"{task}_bal_acc"] = round(balanced_accuracy_score(
                [t.split("_")[i] for t in truth], [p.split("_")[i] for p in pred]), 4)
        for b in ["no box / 0", "(0,0.5)", "[0.5,0.75)", ">=0.75"]:
            m = iou_bin == b
            row[f"f1 iou {b} (n)"] = (
                f"{f1_score(truth[m], pred[m], labels=COMP_CLASSES, average='macro', zero_division=0):.3f}"
                f" ({int(m.sum())})" if m.any() else "-")
        rows.append(row)
        print(json.dumps(row))
    path = out_dir / "experiments" / "detected_crops.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old):
        old = old[~((old.detector == detector) & old.classifier.isin(classifiers))]
    pd.concat([old, pd.DataFrame(rows)]).to_csv(path, index=False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["train-yolo", "evaluate", "report"])
    p.add_argument("--detector", choices=["yolo", "haar", "haar_tuned",
                                          "haar_hardneg_override", "gt"],
                   default="yolo")
    p.add_argument("--classifiers", nargs="+", choices=list(CLASSIFIERS),
                   default=list(CLASSIFIERS))
    p.add_argument("--model", default="yolo11s.pt")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    if args.step == "train-yolo":
        train_yolo(args.out_dir, args.model, args.epochs)
    elif args.step == "evaluate":
        evaluate(args.out_dir, args.detector, args.classifiers)
    else:
        print(pd.read_csv(args.out_dir / "experiments" / "detected_crops.csv").to_string(index=False))


if __name__ == "__main__":
    main()
