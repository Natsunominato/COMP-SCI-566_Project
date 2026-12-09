"""Snapshot WI "Oh Deer" age / antler classification.

Local version of CS_566_Project.ipynb (originally written for Google Colab).

Steps:
  eda      plot class counts for antler_status and age_status
  split    camera-location-grouped 70/15/15 split, searching seeds for the
           split that best preserves class balance -> output/{train,val,test}.csv
  build    prepare image variants and Ultralytics classification folders:
             output/datasets/<variant>/{age,antlers}/{train,val,test}/<class>/
           variants:
             raw   original 4:3 frame (as in the notebook; note Ultralytics
                   center-crops to a square at eval time, losing the edges)
             full  whole frame letterboxed to a square (nothing lost)
             crop  bounding-box crop (+margin) letterboxed to a square
  train    fine-tune a YOLO classifier for --task on --variant, then score
           it on val and test (balanced accuracy, macro F1, per-class recall)
  compare  train every variant x task with identical settings -> results table
  sweep    hyper-parameter sweep on one variant -> results table
  final    score the FINAL seed ensembles on held-out val/test
  predict  predict the official (unlabelled) Kaggle test set
           Snapshot_WI-Oh_Deer_Photos_Test -> output/submission_<variant>.csv

Examples:
  python deep_learning/deer_classifier.py split build
  python deep_learning/deer_classifier.py train --variant crop --task age --epochs 10
  python deep_learning/deer_classifier.py compare
  python deep_learning/deer_classifier.py sweep --variant crop
"""

import argparse
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # repository root
DEFAULT_DATA_DIR = ROOT / "snapshot-wi-oh-deer"
DEFAULT_OUT_DIR = ROOT / "output"

GROUP = "camera_location_seq_no"
TARGETS = ["age_status", "antler_status"]
# task -> (CSV column, dataset folder name, minority class)
TASKS = {
    "age": ("age_status", "age", "young"),
    "antler": ("antler_status", "antlers", "antlered"),
}
SPLITS = ["train", "val", "test"]
VARIANTS = ["raw", "full", "crop"]
PAD_COLOR = (114, 114, 114)  # Ultralytics' letterbox grey
MAX_SIDE = 640               # stored size of prepared images


def labels_csv(data_dir: Path) -> Path:
    return data_dir / "Snapshot_WI-Oh_Deer_data-v2.csv"


def photos_dir(data_dir: Path) -> Path:
    return data_dir / "Snapshot_WI-Oh_Deer_Photos" / "Deer"


# Official (Kaggle) test set: bboxes but no labels -> predict a submission.
def official_csv(data_dir: Path) -> Path:
    return data_dir / "Snapshot_WI-Oh_Deer_test-v1u.csv"


def official_photos_dir(data_dir: Path) -> Path:
    return data_dir / "Snapshot_WI-Oh_Deer_Photos_Test" / "Deer"


# --------------------------------------------------------------------------- #
# EDA
# --------------------------------------------------------------------------- #
def run_eda(data_dir: Path, out_dir: Path, show: bool) -> None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(labels_csv(data_dir))
    print(f"Loaded {len(df)} labelled images from "
          f"{df[GROUP].nunique()} camera locations")

    plots = [
        ("antler_status", "Antler Status", "Antlered vs Antlerless Deer Count"),
        ("age_status", "Age Status", "Adult vs Young Deer Count"),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    for col, xlabel, title in plots:
        counts = df[col].value_counts()
        print(f"\n{counts}")
        plt.figure()
        plt.bar(counts.index, counts.values)
        plt.xlabel(xlabel)
        plt.ylabel("Count")
        plt.title(title)
        path = out_dir / f"{col}_counts.png"
        plt.savefig(path, bbox_inches="tight")
        print(f"Saved {path}")
        if show:
            plt.show()
        plt.close()


# --------------------------------------------------------------------------- #
# Grouped split
# --------------------------------------------------------------------------- #
def run_split(data_dir: Path, out_dir: Path, n_seeds: int) -> None:
    from sklearn.model_selection import GroupShuffleSplit

    df = pd.read_csv(labels_csv(data_dir))
    target_distributions = {
        t: df[t].value_counts(normalize=True) for t in TARGETS
    }

    def distribution_error(subset):
        error = 0.0
        for t in TARGETS:
            expected = target_distributions[t]
            observed = (subset[t].value_counts(normalize=True)
                        .reindex(expected.index, fill_value=0))
            error += np.abs(observed - expected).sum()
        return error

    def split_score(train, val, test):
        splits = [train, val, test]
        desired = [0.70, 0.15, 0.15]
        class_error = sum(distribution_error(s) for s in splits)
        size_error = sum(abs(len(s) / len(df) - d)
                         for s, d in zip(splits, desired))
        return class_error + size_error

    def generate_split(seed):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        train_idx, rest_idx = next(gss.split(df, groups=df[GROUP]))
        train, rest = df.iloc[train_idx], df.iloc[rest_idx]
        gss = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
        val_idx, test_idx = next(gss.split(rest, groups=rest[GROUP]))
        return train, rest.iloc[val_idx], rest.iloc[test_idx]

    best_score, best_split, best_seed = float("inf"), None, None
    for seed in range(n_seeds):
        candidate = generate_split(seed)
        score = split_score(*candidate)
        if score < best_score:
            best_score, best_split, best_seed = score, candidate, seed

    print(f"Best seed: {best_seed}")
    print(f"Best score: {best_score:.4f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in zip(SPLITS, best_split):
        print(f"\n{name}: {len(subset)} images ({len(subset) / len(df):.1%})")
        for t in TARGETS:
            print(subset[t].value_counts(normalize=True).round(3).to_string())
        subset.to_csv(out_dir / f"{name}.csv", index=False)
    print(f"\nWrote split CSVs to {out_dir}")


# --------------------------------------------------------------------------- #
# Build image variants + classification folders
# --------------------------------------------------------------------------- #
def _letterbox_square(im):
    from PIL import Image

    w, h = im.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), PAD_COLOR)
    canvas.paste(im, ((side - w) // 2, (side - h) // 2))
    return canvas


def _prepare_image(job):
    """Write one prepared image. job = (src, dst, variant, bbox, margin)."""
    from PIL import Image, ImageFile

    # One source JPEG (SSWI000000025575326A.jpg) is truncated; load what exists.
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    src, dst, variant, bbox, margin = job
    if os.path.exists(dst):
        return
    im = Image.open(src).convert("RGB")
    if variant == "crop":
        W, H = im.size
        x, y, w, h = bbox
        mx, my = w * margin, h * margin
        box = (max(0, int((x - mx) * W)), max(0, int((y - my) * H)),
               min(W, int(round((x + w + mx) * W))),
               min(H, int(round((y + h + my) * H))))
        im = im.crop(box)
    im = _letterbox_square(im)
    if im.size[0] > MAX_SIDE:
        im = im.resize((MAX_SIDE, MAX_SIDE), Image.BICUBIC)
    im.save(dst, quality=95)


def prepare_variant(data_dir: Path, out_dir: Path, variant: str,
                    margin: float, workers: int, official_test: bool = False) -> dict:
    """Return {filename: path to image to use} for this variant.

    official_test=True prepares the unlabelled Kaggle test set instead.
    """
    if official_test:
        src_dir = official_photos_dir(data_dir)
        df = pd.read_csv(official_csv(data_dir))
        img_dir = out_dir / "images_official_test" / variant
    else:
        src_dir = photos_dir(data_dir)
        df = pd.read_csv(labels_csv(data_dir))
        img_dir = out_dir / "images" / variant
    available = {p.name: p for p in src_dir.rglob("*.jpg")}
    if variant == "raw":
        return available

    img_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for r in df.itertuples():
        if r.filename not in available:
            continue
        bbox = (r.bbox_origin_x, r.bbox_origin_y, r.bbox_width, r.bbox_height)
        jobs.append((str(available[r.filename]), str(img_dir / r.filename),
                     variant, bbox, margin))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_prepare_image, jobs, chunksize=32))
    return {Path(j[1]).name: Path(j[1]) for j in jobs}


def run_build(data_dir: Path, out_dir: Path, variants, margin: float,
              workers: int) -> None:
    for variant in variants:
        images = prepare_variant(data_dir, out_dir, variant, margin, workers)
        print(f"[{variant}] {len(images)} images ready")
        for task, (column, folder, _) in TASKS.items():
            task_root = out_dir / "datasets" / variant / folder
            if task_root.exists():
                shutil.rmtree(task_root)
            n, missing = 0, 0
            for split in SPLITS:
                split_csv = out_dir / f"{split}.csv"
                if not split_csv.exists():
                    raise SystemExit(f"{split_csv} missing - run 'split' first")
                split_df = pd.read_csv(split_csv)
                for filename, label in zip(split_df["filename"], split_df[column]):
                    src = images.get(filename)
                    if src is None:
                        missing += 1
                        continue
                    dst_dir = task_root / split / label.lower()
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    # relative link: tree is not tied to one user's home dir
                    os.symlink(os.path.relpath(Path(src).resolve(),
                                               dst_dir.resolve()),
                               dst_dir / filename)
                    n += 1
            counts = {s: {d.name: len(list(d.iterdir()))
                          for d in sorted((task_root / s).iterdir())}
                      for s in SPLITS}
            print(f"  [{task}] linked {n} images"
                  + (f" ({missing} missing)" if missing else "") + f": {counts}")


# --------------------------------------------------------------------------- #
# Train + evaluate
# --------------------------------------------------------------------------- #
def evaluate(weights: Path, data: Path, split: str, imgsz: int, device,
             minority: str) -> dict:
    """Score a trained classifier on one split folder."""
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 confusion_matrix, f1_score, recall_score)
    from ultralytics import YOLO

    model = YOLO(str(weights))
    files, y_true = [], []
    for cls_dir in sorted((data / split).iterdir()):
        for f in sorted(cls_dir.iterdir()):
            files.append(str(f))
            y_true.append(cls_dir.name)
    y_pred = []
    for i in range(0, len(files), 256):
        for r in model.predict(files[i:i + 256], imgsz=imgsz, device=device,
                               verbose=False):
            y_pred.append(r.names[r.probs.top1])
    labels = sorted(set(y_true))
    minority_recall = recall_score(y_true, y_pred, labels=[minority],
                                   average="macro", zero_division=0)
    return {
        "acc": accuracy_score(y_true, y_pred),
        "bal_acc": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "minority_recall": minority_recall,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }


def train_one(out_dir: Path, variant: str, task: str, tag: str, cfg: dict,
              device, results_csv: Path | None = None) -> dict:
    """Train one config and evaluate on val+test. Skips if already recorded."""
    from ultralytics import YOLO

    run_name = f"{task}_{variant}_{tag}"
    if results_csv is not None and results_csv.exists():
        done = pd.read_csv(results_csv)
        if (done["run"] == run_name).any():
            print(f"--- {run_name}: already in {results_csv.name}, skipping")
            return done[done["run"] == run_name].iloc[0].to_dict()

    folder, minority = TASKS[task][1], TASKS[task][2]
    data = out_dir / "datasets" / variant / folder
    if not data.exists():
        raise SystemExit(f"{data} missing - run 'build' first")

    cfg = dict(cfg)
    model_name = cfg.pop("model", "yolo11n-cls.pt")
    params = dict(epochs=50, imgsz=224, batch=64, seed=0, deterministic=True,
                  workers=4, patience=100)  # 8 workers OOM'd a 16 GB machine
    params.update(cfg)
    print(f"\n=== {run_name}: {model_name} {params} ===")
    model = YOLO(model_name)
    model.train(data=str(data), device=device, project=str(out_dir / "runs"),
                name=run_name, exist_ok=True, plots=True, verbose=False,
                **params)
    run_dir = out_dir / "runs" / run_name
    weights = run_dir / "weights" / "best.pt"

    hist = pd.read_csv(run_dir / "results.csv")
    row = {"run": run_name, "task": task, "variant": variant, "tag": tag,
           "model": model_name, **{k: params[k] for k in ("epochs", "imgsz", "batch")},
           "extra": json.dumps({k: v for k, v in cfg.items()
                                if k not in ("epochs", "imgsz", "batch")}),
           "best_epoch": int(hist.loc[hist["metrics/accuracy_top1"].idxmax(), "epoch"]),
           "train_min": round(hist["time"].iloc[-1] / 60, 1)}
    for split in ("val", "test"):
        m = evaluate(weights, data, split, params["imgsz"], device, minority)
        for k in ("acc", "bal_acc", "macro_f1", "minority_recall"):
            row[f"{split}_{k}"] = round(m[k], 4)
        row[f"{split}_confusion"] = json.dumps(m["confusion"])
    print(f"--- {run_name}: val bal_acc={row['val_bal_acc']:.4f} "
          f"f1={row['val_macro_f1']:.4f} | test bal_acc={row['test_bal_acc']:.4f}")

    if results_csv is not None:
        results_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_csv(results_csv, mode="a", index=False,
                                   header=not results_csv.exists())
    return row


def train_isolated(*args) -> None:
    """Run train_one in a fresh process so dataloader workers / shared memory
    are fully released between runs (one long process ran out of RAM)."""
    import multiprocessing as mp

    proc = mp.get_context("spawn").Process(target=train_one, args=args)
    proc.start()
    proc.join()
    if proc.exitcode != 0:
        raise SystemExit(f"training run {args[1:4]} failed "
                         f"(exit code {proc.exitcode})")


def print_table(results_csv: Path) -> None:
    df = pd.read_csv(results_csv)
    cols = ["run", "model", "imgsz", "extra", "best_epoch", "train_min",
            "val_acc", "val_bal_acc", "val_macro_f1", "val_minority_recall",
            "test_acc", "test_bal_acc", "test_macro_f1", "test_minority_recall"]
    df = df[cols].sort_values(["run"])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print(df.to_string(index=False))
    md = results_csv.with_suffix(".md")
    md.write_text(df.to_markdown(index=False) if _has_tabulate()
                  else df.to_string(index=False))
    print(f"\nWrote {md}")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


# Final models chosen from the sweep (mean val balanced accuracy over 3 seeds):
# each task is an ensemble of the 3 seed runs, averaging class probabilities.
FINAL = {
    "age": ["age_crop_m224_adamw_e100", "age_crop_m224_adamw_e100_s1",
            "age_crop_m224_adamw_e100_s2"],
    "antler": ["antler_crop_s320_adamw_e100", "antler_crop_s320_adamw_e100_s1",
               "antler_crop_s320_adamw_e100_s2"],
}


def final_weights(out_dir: Path, task: str) -> list:
    return [out_dir / "runs" / r / "weights" / "best.pt" for r in FINAL[task]]


def predict_probs(weights: list, files: list, device):
    """Average class probabilities over an ensemble of classifiers.

    Each model predicts at the image size it was trained with.
    """
    from ultralytics import YOLO

    names, total = None, None
    for w in weights:
        w = Path(w)
        if not w.exists():
            raise SystemExit(f"{w} missing - train it first")
        model = YOLO(str(w))
        imgsz = model.ckpt["train_args"]["imgsz"]
        model_names = [model.names[i] for i in range(len(model.names))]
        if names is None:
            names = model_names
        elif names != model_names:
            raise SystemExit(f"class order mismatch in {w}")
        probs = []
        for i in range(0, len(files), 256):
            for r in model.predict(files[i:i + 256], imgsz=imgsz,
                                   device=device, verbose=False):
                probs.append(r.probs.data.cpu().numpy())
        probs = np.stack(probs)
        total = probs if total is None else total + probs
    return names, total / len(weights)


def run_final_eval(out_dir: Path, variant: str, device) -> None:
    """Score the FINAL ensembles (and their members) on held-out val/test."""
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 confusion_matrix, f1_score, recall_score)

    rows = []
    for task, (_, folder, minority) in TASKS.items():
        data = out_dir / "datasets" / variant / folder
        for split in ("val", "test"):
            files, y_true = [], []
            for cls_dir in sorted((data / split).iterdir()):
                for f in sorted(cls_dir.iterdir()):
                    files.append(str(f))
                    y_true.append(cls_dir.name)
            names, probs = predict_probs(final_weights(out_dir, task), files,
                                         device)
            y_pred = [names[i] for i in probs.argmax(1)]
            labels = sorted(set(y_true))
            rows.append({
                "task": task, "split": split, "models": len(FINAL[task]),
                "acc": accuracy_score(y_true, y_pred),
                "bal_acc": balanced_accuracy_score(y_true, y_pred),
                "macro_f1": f1_score(y_true, y_pred, average="macro"),
                "minority_recall": recall_score(y_true, y_pred,
                                                labels=[minority],
                                                average="macro"),
                "confusion": json.dumps(confusion_matrix(
                    y_true, y_pred, labels=labels).tolist()),
                "labels": json.dumps(labels),
            })
    df = pd.DataFrame(rows).round(4)
    print(df.to_string(index=False))
    path = out_dir / "experiments" / "final_ensemble.csv"
    df.to_csv(path, index=False)
    print(f"Wrote {path}")


def run_predict(data_dir: Path, out_dir: Path, variant: str, margin: float,
                workers: int, weights: dict, device) -> None:
    """Predict the official test set and write a Kaggle-format submission."""
    images = prepare_variant(data_dir, out_dir, variant, margin, workers,
                             official_test=True)
    test_df = pd.read_csv(official_csv(data_dir))
    files = [str(images[f]) for f in test_df["filename"]]
    sub = pd.DataFrame({"filename": test_df["filename"]})
    for task, column in (("antler", "antler_status"), ("age", "age_status")):
        names, probs = predict_probs(weights[task], files, device)
        sub[column] = [names[i].upper() for i in probs.argmax(1)]
        print(f"[{task}] {len(weights[task])} model(s): "
              f"{sub[column].value_counts().to_dict()}")
    path = out_dir / f"submission_{variant}.csv"
    sub.to_csv(path, index=False)
    print(f"Wrote {len(sub)} predictions to {path}")


# Hyper-parameter sweep grid (applied on top of train_one defaults).
SWEEP = {
    "n224":        {"model": "yolo11n-cls.pt", "imgsz": 224},
    "s224":        {"model": "yolo11s-cls.pt", "imgsz": 224},
    "m224":        {"model": "yolo11m-cls.pt", "imgsz": 224},
    "n320":        {"model": "yolo11n-cls.pt", "imgsz": 320},
    "s320":        {"model": "yolo11s-cls.pt", "imgsz": 320},
    "s224_adamw":  {"model": "yolo11s-cls.pt", "imgsz": 224,
                    "optimizer": "AdamW", "lr0": 0.0005, "cos_lr": True},
    "s224_drop":   {"model": "yolo11s-cls.pt", "imgsz": 224, "dropout": 0.2,
                    "erasing": 0.2},
    "s224_e100":   {"model": "yolo11s-cls.pt", "imgsz": 224, "epochs": 100,
                    "cos_lr": True},
    # Longer runs combining the round-1 winners
    "m224_adamw_e100": {"model": "yolo11m-cls.pt", "imgsz": 224, "epochs": 100,
                        "optimizer": "AdamW", "lr0": 0.0005, "cos_lr": True},
    "s320_adamw_e100": {"model": "yolo11s-cls.pt", "imgsz": 320, "epochs": 100,
                        "optimizer": "AdamW", "lr0": 0.0005, "cos_lr": True},
    "s384_adamw_e100": {"model": "yolo11s-cls.pt", "imgsz": 384, "epochs": 100,
                        "batch": 32, "optimizer": "AdamW", "lr0": 0.0005,
                        "cos_lr": True},
}
# Seed repeats (<config>_s1, <config>_s2) to measure run-to-run noise.
for _name in ["n224", "m224_adamw_e100", "s320_adamw_e100"]:
    for _seed in (1, 2):
        SWEEP[f"{_name}_s{_seed}"] = {**SWEEP[_name], "seed": _seed}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("steps", nargs="+",
                   choices=["eda", "split", "build", "train", "compare",
                            "sweep", "final", "predict", "all"])
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--seeds", type=int, default=500,
                   help="number of split seeds to search")
    p.add_argument("--variant", choices=VARIANTS, default="crop")
    p.add_argument("--margin", type=float, default=0.10,
                   help="bbox margin (fraction of box size) for crop variant")
    p.add_argument("--task", choices=["age", "antler", "both"], default="both")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--model", default="yolo11n-cls.pt")
    p.add_argument("--configs", nargs="*", default=None,
                   help=f"subset of sweep configs: {list(SWEEP)}")
    p.add_argument("--device", default=None, help="e.g. 0 or cpu (default: auto)")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--age-weights", nargs="+", default=None,
                   help="predict: age model(s) to ensemble (default: FINAL)")
    p.add_argument("--antler-weights", nargs="+", default=None,
                   help="predict: antler model(s) to ensemble (default: FINAL)")
    p.add_argument("--show", action="store_true", help="display EDA plots")
    args = p.parse_args()

    steps = (["eda", "split", "build", "train"] if "all" in args.steps
             else args.steps)
    tasks = ["age", "antler"] if args.task == "both" else [args.task]
    base = {"model": args.model, "epochs": args.epochs, "imgsz": args.imgsz,
            "batch": args.batch}

    if "eda" in steps:
        run_eda(args.data_dir, args.out_dir, args.show)
    if "split" in steps:
        run_split(args.data_dir, args.out_dir, args.seeds)
    if "build" in steps:
        run_build(args.data_dir, args.out_dir, VARIANTS, args.margin,
                  args.workers)
    if "train" in steps:
        for task in tasks:
            train_one(args.out_dir, args.variant, task, "single", base,
                      args.device)
    if "compare" in steps:
        results = args.out_dir / "experiments" / "compare.csv"
        for task in tasks:
            for variant in VARIANTS:
                train_isolated(args.out_dir, variant, task, "base", base,
                               args.device, results)
        print_table(results)
    if "sweep" in steps:
        results = args.out_dir / "experiments" / f"sweep_{args.variant}.csv"
        names = args.configs or list(SWEEP)
        for task in tasks:
            for name in names:
                train_isolated(args.out_dir, args.variant, task, name,
                               SWEEP[name], args.device, results)
        print_table(results)
    if "final" in steps:
        run_final_eval(args.out_dir, args.variant, args.device)
    if "predict" in steps:
        weights = {
            "age": args.age_weights or final_weights(args.out_dir, "age"),
            "antler": args.antler_weights or final_weights(args.out_dir, "antler"),
        }
        run_predict(args.data_dir, args.out_dir, args.variant, args.margin,
                    args.workers, weights, args.device)


if __name__ == "__main__":
    main()
