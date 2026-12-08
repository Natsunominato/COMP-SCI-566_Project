"""Detector baselines (RT-DETR transformer vs YOLO11 CNN) for the Oh Deer task.

Unlike deer_classifier.py, which classifies the provided bounding-box crop,
these models see the whole frame and must find the deer themselves. Labels
collapse to three detection classes that determine both targets:

    buck = ADULT + ANTLERED,  doe = ADULT + ANTLERLESS,  fawn = YOUNG (+ANTLERLESS)

Per image, the highest-confidence detection's class is the prediction (no
detection -> majority class "doe"), scored with the same metrics and the same
camera-grouped val/test split as the classifiers (run deer_classifier.py
split first).

Usage:
  python deep_learning/detr_compare.py build
  python deep_learning/detr_compare.py train --model rtdetr-l.pt --epochs 50
  python deep_learning/detr_compare.py train --model yolo11s.pt --epochs 50
  python deep_learning/detr_compare.py report
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from deer_classifier import (DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, SPLITS, TASKS,
                             photos_dir)

CLASSES = ["buck", "doe", "fawn"]
DET_SIZE = 640  # stored image width (aspect kept, 640x480)


def det_class(age: str, antler: str) -> int:
    if age.upper() == "YOUNG":
        return CLASSES.index("fawn")
    return CLASSES.index("buck" if antler.upper() == "ANTLERED" else "doe")


def class_to_labels(name: str) -> dict:
    return {"age": "young" if name == "fawn" else "adult",
            "antler": "antlered" if name == "buck" else "antlerless"}


def _resize(job):
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True  # one truncated source JPEG
    src, dst = job
    if os.path.exists(dst):
        return
    im = Image.open(src).convert("RGB")
    w, h = im.size
    im.resize((DET_SIZE, round(h * DET_SIZE / w)), Image.BICUBIC).save(
        dst, quality=95)


def run_build(data_dir: Path, out_dir: Path, workers: int) -> Path:
    """YOLO-format detection dataset: det/{images,labels}/{split}/."""
    root = out_dir / "det"
    src = {p.name: p for p in photos_dir(data_dir).rglob("*.jpg")}
    jobs = []
    for split in SPLITS:
        df = pd.read_csv(out_dir / f"{split}.csv")
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for r in df.itertuples():
            jobs.append((str(src[r.filename]),
                         str(root / "images" / split / r.filename)))
            # bbox is normalized top-left x,y,w,h -> YOLO normalized cx,cy,w,h
            cx = r.bbox_origin_x + r.bbox_width / 2
            cy = r.bbox_origin_y + r.bbox_height / 2
            label = root / "labels" / split / (Path(r.filename).stem + ".txt")
            label.write_text(f"{det_class(r.age_status, r.antler_status)} "
                             f"{cx:.6f} {cy:.6f} {r.bbox_width:.6f} "
                             f"{r.bbox_height:.6f}\n")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_resize, jobs, chunksize=32))
    yaml = root / "deer.yaml"
    # no `path:` -> Ultralytics resolves splits relative to this yaml, so the
    # dataset is not tied to one user's home dir
    yaml.write_text("train: images/train\nval: images/val\n"
                    "test: images/test\nnames:\n"
                    + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    print(f"Built {len(jobs)} images + labels in {root}")
    return yaml


def run_train(out_dir: Path, model_name: str, epochs: int, imgsz: int,
              batch: int, workers: int, device, tag: str) -> None:
    from ultralytics import RTDETR, YOLO

    yaml = out_dir / "det" / "deer.yaml"
    cls = RTDETR if "rtdetr" in model_name else YOLO
    name = tag or f"det_{Path(model_name).stem}_e{epochs}"
    model = cls(model_name)
    model.train(data=str(yaml), epochs=epochs, imgsz=imgsz, batch=batch,
                workers=workers, device=device, seed=0, deterministic=True,
                project=str(out_dir / "runs"), name=name, exist_ok=True,
                verbose=False)
    evaluate_run(out_dir, name, imgsz, device)


def evaluate_run(out_dir: Path, name: str, imgsz: int, device) -> None:
    """Top-detection classification metrics + detection mAP on val/test."""
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 confusion_matrix, f1_score, recall_score)
    from ultralytics import RTDETR, YOLO

    run_dir = out_dir / "runs" / name
    weights = run_dir / "weights" / "best.pt"
    cls = RTDETR if "rtdetr" in name else YOLO
    model = cls(str(weights))
    hist = pd.read_csv(run_dir / "results.csv")
    hist.columns = hist.columns.str.strip()
    rows = []
    for split in ("val", "test"):
        df = pd.read_csv(out_dir / f"{split}.csv")
        files = [str(out_dir / "det" / "images" / split / f)
                 for f in df["filename"]]
        top, no_det = [], 0
        for i in range(0, len(files), 64):
            for r in model.predict(files[i:i + 64], imgsz=imgsz, conf=0.001,
                                   device=device, verbose=False):
                if len(r.boxes):
                    top.append(CLASSES[int(r.boxes.cls[r.boxes.conf.argmax()])])
                else:
                    top.append("doe")
                    no_det += 1
        det = model.val(data=str(out_dir / "det" / "deer.yaml"), split=split,
                        imgsz=imgsz, device=device, verbose=False, plots=False,
                        project=str(out_dir / "runs"), name=f"{name}_{split}",
                        exist_ok=True)
        row = {"run": name, "split": split, "no_detection": no_det,
               "map50": round(float(det.box.map50), 4),
               "map50_95": round(float(det.box.map), 4),
               "best_epoch": int(hist.loc[hist["metrics/mAP50-95(B)"].idxmax(),
                                          "epoch"]),
               "train_min": round(hist["time"].iloc[-1] / 60, 1)}
        for task, (column, _, minority) in TASKS.items():
            y_true = df[column].str.lower().tolist()
            y_pred = [class_to_labels(c)[task] for c in top]
            labels = sorted(set(y_true))
            row[f"{task}_acc"] = round(accuracy_score(y_true, y_pred), 4)
            row[f"{task}_bal_acc"] = round(
                balanced_accuracy_score(y_true, y_pred), 4)
            row[f"{task}_macro_f1"] = round(
                f1_score(y_true, y_pred, average="macro"), 4)
            row[f"{task}_minority_recall"] = round(recall_score(
                y_true, y_pred, labels=[minority], average="macro"), 4)
            row[f"{task}_confusion"] = json.dumps(confusion_matrix(
                y_true, y_pred, labels=labels).tolist())
        rows.append(row)
        print(f"--- {name} {split}: age bal_acc={row['age_bal_acc']:.4f} "
              f"antler bal_acc={row['antler_bal_acc']:.4f} "
              f"mAP50={row['map50']:.3f} no_det={no_det}")
    path = out_dir / "experiments" / "detectors.csv"
    pd.DataFrame(rows).to_csv(path, mode="a", index=False,
                              header=not path.exists())


def run_report(out_dir: Path) -> None:
    det = pd.read_csv(out_dir / "experiments" / "detectors.csv")
    fin = pd.read_csv(out_dir / "experiments" / "final_ensemble.csv")
    cmp_ = pd.read_csv(out_dir / "experiments" / "compare.csv")
    rows = []
    for split in ("val", "test"):
        for variant in ("raw", "crop"):
            r = {"model": f"yolo11n-cls ({variant})", "split": split}
            for task in TASKS:
                x = cmp_[(cmp_.task == task) & (cmp_.variant == variant)].iloc[0]
                r[f"{task}_bal_acc"] = x[f"{split}_bal_acc"]
                r[f"{task}_macro_f1"] = x[f"{split}_macro_f1"]
            rows.append(r)
        r = {"model": "final cls ensemble (crop)", "split": split}
        for task in TASKS:
            x = fin[(fin.task == task) & (fin.split == split)].iloc[0]
            r[f"{task}_bal_acc"] = x["bal_acc"]
            r[f"{task}_macro_f1"] = x["macro_f1"]
        rows.append(r)
        for x in det[det.split == split].itertuples():
            rows.append({"model": x.run, "split": split,
                         **{f"{t}_{m}": getattr(x, f"{t}_{m}")
                            for t in TASKS for m in ("bal_acc", "macro_f1")}})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(out_dir / "experiments" / "detector_vs_classifier.csv",
              index=False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["build", "train", "eval", "report"])
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--model", default="rtdetr-l.pt")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--name", default=None, help="run name (train/eval)")
    args = p.parse_args()
    out_dir = args.out_dir.resolve()

    if args.step == "build":
        run_build(args.data_dir, out_dir, 8)
    elif args.step == "train":
        run_train(out_dir, args.model, args.epochs, args.imgsz, args.batch,
                  args.workers, args.device, args.name)
    elif args.step == "eval":
        evaluate_run(out_dir, args.name, args.imgsz, args.device)
    else:
        run_report(out_dir)


if __name__ == "__main__":
    main()
