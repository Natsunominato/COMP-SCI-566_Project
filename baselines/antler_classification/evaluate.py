"""evaluate.py - split the data, run train.py for full-image and cropped-box, then compare the two.

    python evaluate.py --data-dir data --img-dir data/Snapshot_WI-Oh_Deer_Photos/Deer

Quick smoke test:  add  --arch resnet18 --epochs 1 --workers 0
This file does no training itself: it calls train.py (same folder) once per input type, then reads the
results.json / test_preds.csv that train.py saves in runs/<arch>_<mode>_<target>/.
Outputs (in runs/): results_table.csv, confusion_matrices.png
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from load_labels import load_labels
from splits import check_splits, make_splits, save_splits

RUNS = {"full": "Full image", "gt_crop": "Cropped box"}   # train.py --mode value -> name in table/plots
TRAIN_PY = Path(__file__).resolve().parent / "train.py"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--target", default="antler", choices=["antler", "adult"])
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--resplit", action="store_true", help="rebuild splits even if they already exist")
    ap.add_argument("--reuse", action="store_true", help="skip training a mode whose results already exist")
    return ap.parse_args()


def get_splits(args):
    split_dir = Path(args.data_dir) / "splits"
    if args.resplit or not (split_dir / "test.csv").exists():
        train, val, test = make_splits(load_labels(args.data_dir), seed=args.seed)
        check_splits(train, val, test)
        save_splits(train, val, test, split_dir)
        print("created splits in", split_dir)
    else:
        print("using existing splits in", split_dir)


def run_training(mode, args):
    """Call train.py for one input type; return its saved test predictions and validation-chosen threshold."""
    run_dir = Path(args.out_dir) / f"{args.arch}_{mode}_{args.target}"
    if args.reuse and (run_dir / "results.json").exists() and (run_dir / "test_preds.csv").exists():
        print(f"[{mode}] reusing results in {run_dir}")
    else:
        cmd = [sys.executable, str(TRAIN_PY),
               "--data-dir", args.data_dir, "--img-dir", args.img_dir, "--mode", mode,
               "--target", args.target, "--arch", args.arch, "--epochs", str(args.epochs),
               "--batch-size", str(args.batch_size), "--lr", str(args.lr), "--size", str(args.size),
               "--workers", str(args.workers), "--seed", str(args.seed), "--out-dir", args.out_dir]
        print("\n>>", " ".join(cmd))
        subprocess.run(cmd, check=True)
    thr = json.load(open(run_dir / "results.json"))["threshold"]
    preds = pd.read_csv(run_dir / "test_preds.csv")
    return preds.prob.values, preds.label.values.astype(int), float(thr)


def report(results, out_root, show=True):
    """results: {mode: (probs, labels, threshold)} -> metrics table + confusion matrices."""
    rows = []
    for mode, (probs, ys, thr) in results.items():
        pred = (probs > thr).astype(int)
        rows.append({"Input": RUNS[mode],
                     "Accuracy": accuracy_score(ys, pred),
                     "Macro F1": f1_score(ys, pred, average="macro", zero_division=0),
                     "Antlered F1": f1_score(ys, pred, zero_division=0),
                     "Antlered Precision": precision_score(ys, pred, zero_division=0),
                     "Antlered Recall": recall_score(ys, pred, zero_division=0)})
    table = pd.DataFrame(rows).set_index("Input")
    out_root.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(out_root / "results_table.csv")
    print("\nTest-set results\n" + table.round(4).to_string())

    fig, axs = plt.subplots(1, len(results), figsize=(4.6 * len(results), 4.2))
    for ax, (mode, (probs, ys, thr)) in zip(np.atleast_1d(axs), results.items()):
        cm = confusion_matrix(ys, (probs > thr).astype(int), labels=[0, 1])
        pct = cm / cm.sum(axis=1, keepdims=True)           # share of each true class
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.0%})", ha="center", va="center",
                        color="white" if pct[i, j] > 0.5 else "black")
        ax.set_xticks([0, 1], ["antlerless", "antlered"]); ax.set_yticks([0, 1], ["antlerless", "antlered"])
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{RUNS[mode]} (thr={thr:.2f})")
    fig.tight_layout()
    fig.savefig(out_root / "confusion_matrices.png", dpi=150)
    print(f"\nsaved {out_root / 'results_table.csv'} and {out_root / 'confusion_matrices.png'}")
    if show:
        plt.show()
    return table


def main():
    args = parse_args()
    get_splits(args)
    results = {mode: run_training(mode, args) for mode in RUNS}
    report(results, Path(args.out_dir))


if __name__ == "__main__":
    main()