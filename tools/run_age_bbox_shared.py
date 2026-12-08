"""Re-run the age bounding-box perturbation study (age_classification/
OhDeer_Age_GitHub_Ready/run_bbox_perturbation.py) unchanged.

That script evaluates one frozen GT-crop ResNet18 age checkpoint on GT boxes
and on deliberately wrong boxes (padded, shrunk, shifted). We run it:

  shared_s42..s44   on the team's 748-image camera-grouped test split, with the
                    age checkpoints trained on the shared split (3 seeds)
  original          on their 732-image image-level test list, with our re-run of
                    their original-protocol checkpoint (their own checkpoint was
                    not distributed, so the GT-consistency check is skipped)

Outputs: output/team/age_bbox_<run>/ and output/team/age_bbox_summary.csv
(mean +/- sd over the shared seeds).

Usage: python tools/run_age_bbox_shared.py
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "age_classification" / "OhDeer_Age_GitHub_Ready"
TEAM = ROOT / "output" / "team"
CSV = ROOT / "splits" / "age_clean.csv"


def run(name: str, ckpt: Path, test: pd.DataFrame) -> pd.DataFrame:
    out = TEAM / f"age_bbox_{name}"
    if not (out / "summary.csv").exists():
        out.mkdir(parents=True, exist_ok=True)
        test[["filename", "age_status"]].to_csv(out / "test_list.csv", index=False)
        with open(out / "run.log", "w") as log:
            subprocess.run([sys.executable, str(PKG / "run_bbox_perturbation.py"),
                            "--images", str(ROOT / "snapshot-wi-oh-deer"),
                            "--checkpoint", str(ckpt), "--csv", str(CSV),
                            "--test-list", str(out / "test_list.csv"),
                            "--reference-predictions", str(out / "none.csv"),
                            "--expected-count", str(len(test)), "--out", str(out)],
                           cwd=PKG, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"done {name}", flush=True)
    return pd.read_csv(out / "summary.csv").assign(run=name)


def main() -> None:
    labels = pd.read_csv(CSV)
    team = pd.read_csv(ROOT / "splits" / "team_split.csv")
    shared_test = labels[labels.filename.isin(team.filename[team.split == "test"])]
    rows = [run(f"shared_s{s}", TEAM / f"age_shared_s{s}" / "age_resnet18_crop.pt",
                shared_test) for s in (42, 43, 44)]
    split = json.loads((TEAM / "age_original" / "age_splits_image.json").read_text())
    orig_test = labels[labels.filename.map(split["assignments"]) == "test"]
    rows.append(run("original", TEAM / "age_original" / "age_resnet18_crop.pt", orig_test))

    df = pd.concat(rows)
    shared = df[df.run.str.startswith("shared")]
    cols = ["macro_f1", "delta_macro_f1", "young_recall", "delta_young_recall",
            "mean_gt_iou"]
    agg = shared.groupby("condition", sort=False)[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    orig = df[df.run == "original"].set_index("condition")[["macro_f1", "delta_macro_f1"]]
    agg = agg.join(orig.add_prefix("original_split_")).round(4)
    agg.to_csv(TEAM / "age_bbox_summary.csv")
    print(agg.to_string())


if __name__ == "__main__":
    main()
