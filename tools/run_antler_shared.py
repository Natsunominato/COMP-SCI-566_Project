"""Re-run the antler ResNet18 baseline (baselines/antler_classification/) unchanged.

Their evaluate.py trains the full-image and GT-crop models with train.py and
reads splits from <data-dir>/splits/{train,val,test}.csv, creating them only if
they do not exist. We stage two data folders under output/team/:

  antler_original/  their protocol: stratified image-level split, seed 42,
                    built by their own make_splits() from all 4,880 rows (this
                    reproduces their committed 732 test images exactly; their
                    README says one unreadable image was removed, but the
                    committed split includes it - dataset.py loads it anyway)
  antler_shared/    the team's camera-grouped split (splits/team_split.csv),
                    written in their split format; trained with seeds 42-44

Usage:
  python tools/run_antler_shared.py              # original + shared x 3 seeds
  python tools/run_antler_shared.py summary
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "baselines" / "antler_classification"
DATA = ROOT / "snapshot-wi-oh-deer"
IMAGES = DATA / "Snapshot_WI-Oh_Deer_Photos" / "Deer"
TEAM = ROOT / "output" / "team"
SEEDS = (42, 43, 44)
LOCS = "Snapshot_WI-Oh_Deer_locs-v2.csv"
LABELS = "Snapshot_WI-Oh_Deer_data-v2.csv"

sys.path.insert(0, str(PKG))


def stage(name: str, labels_csv: Path) -> Path:
    d = TEAM / name
    d.mkdir(parents=True, exist_ok=True)
    for src, dst in ((labels_csv, LABELS), (DATA / LOCS, LOCS)):
        link = d / dst
        if not link.exists():
            link.symlink_to(os.path.relpath(src, d))
    return d


def shared_splits(d: Path) -> None:
    from load_labels import load_labels
    from splits import check_splits, save_splits

    if (d / "splits" / "test.csv").exists():
        return
    df = load_labels(d)
    team = pd.read_csv(ROOT / "splits" / "team_split.csv")
    split = df.filename.map(dict(zip(team.filename, team.split)))
    assert split.notna().all()
    parts = [df[split == s] for s in ("train", "val", "test")]
    check_splits(*parts)
    save_splits(*parts, d / "splits", info={"source": "splits/team_split.csv",
                                            "method": "camera-grouped (team)"})


def run_eval(data_dir: Path, out_dir: Path, seed: int) -> None:
    if (out_dir / "results_table.csv").exists():
        print(f"skip {out_dir.name}: done")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg")
    with open(out_dir / "run.log", "w") as log:
        subprocess.run([sys.executable, str(PKG / "evaluate.py"),
                        "--data-dir", str(data_dir), "--img-dir", str(IMAGES),
                        "--seed", str(seed), "--out-dir", str(out_dir), "--workers", "4"],
                       cwd=PKG, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"done {out_dir.name}", flush=True)


def summary() -> pd.DataFrame:
    rows = []
    for run in sorted(TEAM.glob("antler_*_s*")) + [TEAM / "antler_original_run"]:
        for mode in ("full", "gt_crop"):
            f = run / f"resnet18_{mode}_antler" / "results.json"
            if f.exists():
                r = json.loads(f.read_text())
                rows.append({"run": run.name, "mode": mode, "threshold": r["threshold"],
                             **{f"test_{k}": round(v, 4) for k, v in r["test"].items()}})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    return df


def main() -> None:
    if sys.argv[1:] == ["summary"]:
        summary()
        return
    orig = stage("antler_original", DATA / LABELS)
    run_eval(orig, TEAM / "antler_original_run", 42)  # their make_splits(seed 42)
    shared = stage("antler_shared", DATA / LABELS)
    shared_splits(shared)
    for seed in SEEDS:
        run_eval(shared, TEAM / f"antler_shared_s{seed}", seed)
    ref = set(pd.read_csv(PKG / "runs/resnet18_gt_crop_antler/test_preds.csv").filename)
    got = set(pd.read_csv(orig / "splits" / "test.csv").filename)
    print(f"original-protocol test images matching their committed run: {len(ref & got)}/{len(ref)}")
    summary()


if __name__ == "__main__":
    main()
