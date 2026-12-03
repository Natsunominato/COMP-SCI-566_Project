"""Tune the classical Haar + linear SVM detector with its own pipeline.

Runs baselines/deer_detection (`python -m ohdeer ...`) unchanged. Protocol:

  tune   our train -> their train, our val -> their val; test images are
         excluded entirely. One-factor-at-a-time changes to their
         configs/kaggle_final.json; the selection metric is val AP@0.5.
  final  the chosen config is retrained on train+val and evaluated once on
         our held-out test (their "val" slot), same as the untuned run.

Hard-negative mining is NOT tuned: their pipeline deliberately refuses it
while annotation completeness is unverified.

Usage:
  python tools/tune_haar.py tune
  python tools/tune_haar.py final --config <name>
  python tools/tune_haar.py report
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "baselines" / "deer_detection"
WORK = ROOT / "output" / "team" / "detection" / "tune"
IMAGES = ROOT / "snapshot-wi-oh-deer" / "Snapshot_WI-Oh_Deer_Photos" / "Deer"
TRUNCATED = "SSWI000000025575326A.jpg"

# one change at a time relative to their final config
CONFIGS = {
    "base": {},
    "svm_c_0.001": {"svm_c": 0.001},
    "svm_c_0.1": {"svm_c": 0.1},
    "balanced": {"svm_class_weight": "balanced"},
    "features_512": {"n_features": 512},
    "neg_128": {"negative_per_image": 128},
    "max_side_640": {"max_side": 640},
    "stride_0.125": {"stride_fraction": 0.125},
    # round 2: combine the one-factor winners (still selected on val only)
    "neg128+side640": {"negative_per_image": 128, "max_side": 640},
    "neg128+c0.1": {"negative_per_image": 128, "svm_c": 0.1},
    "side640+c0.1": {"max_side": 640, "svm_c": 0.1},
    "neg128+side640+c0.1": {"negative_per_image": 128, "max_side": 640,
                            "svm_c": 0.1},
}


def run(args, log):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OHDEER_INFERENCE_WORKERS="4")
    with open(log, "a") as f:
        subprocess.run([sys.executable, "-m", "ohdeer", *args], cwd=PKG, env=env,
                       stdout=f, stderr=subprocess.STDOUT, check=True)


def stage(name: str, mapping: dict) -> Path:
    """Folder of links + filtered CSV + manifest for one split mapping."""
    d = WORK / name
    raw = d / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(ROOT / "splits" / "age_clean.csv")  # no truncated JPEG
    team = pd.read_csv(ROOT / "splits" / "team_split.csv")
    team = team[(team.filename != TRUNCATED) & team.split.isin(mapping)]
    labels[labels.filename.isin(team.filename)].to_csv(
        raw / "Snapshot_WI-Oh_Deer_data-v2.csv", index=False)
    link = raw / "Deer"
    if not link.exists():
        link.symlink_to(os.path.relpath(IMAGES, raw))
    team.assign(split=team.split.map(mapping)).rename(
        columns={"filename": "image_id"})[["image_id", "split"]].to_csv(
        d / "split.csv", index=False)
    manifest = d / "manifest.json"
    if not manifest.exists():
        run(["prepare-kaggle", "--root", str(raw), "--output", str(manifest),
             "--shared-split", str(d / "split.csv")], d / "prepare.log")
    return manifest


def run_config(manifest: Path, name: str, out: Path) -> dict:
    base = json.loads((PKG / "configs" / "kaggle_final.json").read_text())
    cfg = {**base, **CONFIGS[name]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    if not (out / "metrics.json").exists():
        run(["run", "--manifest", str(manifest), "--image-root", str(IMAGES),
             "--config", str(out / "config.json"), "--output", str(out)],
            out / "run.log")
    m = json.loads((out / "metrics.json").read_text())
    t = json.loads((out / "training.json").read_text())
    i = json.loads((out / "inference.json").read_text())
    return {"config": name, "change": json.dumps(CONFIGS[name]),
            "images": m["images"], "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4), "f1": round(m["f1"], 4),
            "ap50": round(m["ap_at_iou"], 4),
            "train_s": round(t["training_seconds"]),
            "s_per_image": round(i["mean_seconds"], 3)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["tune", "final", "report"])
    p.add_argument("--config", default=None)
    p.add_argument("--configs", nargs="+", default=list(CONFIGS))
    args = p.parse_args()

    if args.step == "tune":
        manifest = stage("tune_split", {"train": "train", "val": "val"})
        path = WORK / "tune_val.csv"
        for name in args.configs:
            row = run_config(manifest, name, WORK / "runs" / name)
            print(json.dumps(row), flush=True)
            old = pd.read_csv(path) if path.exists() else pd.DataFrame()
            if len(old):
                old = old[old.config != name]
            pd.concat([old, pd.DataFrame([row])]).to_csv(path, index=False)
    elif args.step == "final":
        manifest = stage("final_split", {"train": "train", "val": "train",
                                         "test": "val"})
        row = run_config(manifest, args.config, WORK / "final" / args.config)
        row["config"] = f"{args.config} (train+val -> test)"
        print(json.dumps(row))
        path = WORK / "final_test.csv"
        old = pd.read_csv(path) if path.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame([row])]).to_csv(path, index=False)
    else:
        for f in ("tune_val.csv", "final_test.csv"):
            if (WORK / f).exists():
                print(f"== {f}")
                print(pd.read_csv(WORK / f).to_string(index=False))


if __name__ == "__main__":
    main()
