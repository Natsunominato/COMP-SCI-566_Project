"""Export the team's shared camera-grouped split for every component.

Source: output/{train,val,test}.csv written by `deer_classifier.py split`
(GroupShuffleSplit by camera_location_seq_no, 70/15/15, seed searched for
class balance). Writes to splits/:

  team_split.csv            filename,camera_location_seq_no,split  (train/val/test)
  age_split_site.json       age_classification --split-file format (--split-mode site);
                            excludes the one truncated JPEG, matching that
                            component's cleaned CSV
  age_clean.csv             annotation CSV without the truncated JPEG
  detection_split.csv       baselines/deer_detection --shared-split format; that
                            pipeline only knows train/val, so our train+val -> train
                            and our test -> val (its evaluation split)

Usage: python tools/export_team_split.py
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
SPLITS = ROOT / "splits"
LABELS = ROOT / "snapshot-wi-oh-deer" / "Snapshot_WI-Oh_Deer_data-v2.csv"
TRUNCATED = {"SSWI000000025575326A.jpg"}  # fails strict JPEG decoding


def main() -> None:
    SPLITS.mkdir(exist_ok=True)
    team = pd.concat([pd.read_csv(OUT / f"{s}.csv").assign(split=s)
                      for s in ("train", "val", "test")])
    team = team[["filename", "camera_location_seq_no", "split"]].sort_values("filename")
    assert team.filename.is_unique
    assert team.groupby("camera_location_seq_no").split.nunique().max() == 1, \
        "a camera appears in more than one split"
    team.to_csv(SPLITS / "team_split.csv", index=False)

    labels = pd.read_csv(LABELS)
    assert set(labels.filename) == set(team.filename)
    labels[~labels.filename.isin(TRUNCATED)].to_csv(SPLITS / "age_clean.csv",
                                                    index=False)
    clean = team[~team.filename.isin(TRUNCATED)]
    (SPLITS / "age_split_site.json").write_text(json.dumps(
        {"method": "site", "seed": "team_split",
         "assignments": dict(zip(clean.filename, clean.split))}, indent=1))

    det = team.assign(split=team.split.map(
        {"train": "train", "val": "train", "test": "val"}))
    det.rename(columns={"filename": "image_id"})[["image_id", "split"]].to_csv(
        SPLITS / "detection_split.csv", index=False)

    print(team.split.value_counts().to_string())
    print(f"truncated image(s) {sorted(TRUNCATED)} are in split(s): "
          f"{sorted(team[team.filename.isin(TRUNCATED)].split)}")
    print(f"Wrote {sorted(p.name for p in SPLITS.iterdir())} to {SPLITS}")


if __name__ == "__main__":
    main()
