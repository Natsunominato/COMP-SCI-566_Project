"""Error breakdowns on the held-out test split (proposal section 6).

Per test image:
  night    infrared frame: mean HSV saturation of the original photo < 12/255
           (trail-camera IR images are effectively grayscale)
  size     deer box area / frame area: small < 0.10 <= medium < 0.30 <= large
           (same bins as the age-classification component's analysis)

Every output/predictions/<method>__test.csv (filename,pred with pred in the
3-class Kaggle label) is scored overall and per group with the Kaggle macro F1.

Usage:
  python analysis_breakdown.py export-vit     # ViT probe test predictions
  python analysis_breakdown.py report
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from deer_classifier import DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, photos_dir

COMP_CLASSES = ["ADULT_ANTLERED", "ADULT_ANTLERLESS", "YOUNG_ANTLERLESS"]
NIGHT_SAT = 12


def comp_labels(df):
    return (df.age_status.str.upper() + "_" + df.antler_status.str.upper()).to_numpy()


def comp_f1(t, p):
    from sklearn.metrics import f1_score

    return f1_score(t, p, labels=COMP_CLASSES, average="macro", zero_division=0)


def _saturation(path):
    import cv2

    im = cv2.imread(str(path))
    if im is None:  # the truncated JPEG: decode what PIL can
        from PIL import Image, ImageFile

        ImageFile.LOAD_TRUNCATED_IMAGES = True
        im = cv2.cvtColor(np.array(Image.open(path).convert("RGB")),
                          cv2.COLOR_RGB2BGR)
    small = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1].mean())


def attributes(out_dir: Path, split: str = "test") -> pd.DataFrame:
    path = out_dir / "analysis" / f"attributes_{split}.csv"
    if path.exists():
        return pd.read_csv(path)
    from concurrent.futures import ProcessPoolExecutor

    df = pd.read_csv(out_dir / f"{split}.csv")
    src = photos_dir(DEFAULT_DATA_DIR)
    with ProcessPoolExecutor(4) as ex:
        sat = list(ex.map(_saturation, [src / f for f in df.filename], chunksize=16))
    area = df.bbox_width * df.bbox_height
    att = pd.DataFrame({
        "filename": df.filename, "saturation": np.round(sat, 2),
        "light": np.where(np.array(sat) < NIGHT_SAT, "night_ir", "day"),
        "box_area": area.round(4),
        "size": pd.cut(area, [0, 0.10, 0.30, 1.01],
                       labels=["small", "medium", "large"]).astype(str),
        "month": df.month, "truth": comp_labels(df)})
    path.parent.mkdir(parents=True, exist_ok=True)
    att.to_csv(path, index=False)
    return att


def export_vit(out_dir: Path, spec: str = "dinov2_b448") -> None:
    """Test predictions of the frozen-ViT 3-class probe (fit on train only)."""
    from vit_compare import SPLITS, comp_labels as cl, make_probe, split_table, \
        stacked_features

    row = pd.read_csv(out_dir / "experiments" / "vit_probe3.csv").query("spec == @spec").iloc[0]
    cw = None if row.class_weight == "none" else row.class_weight
    X = stacked_features(spec, out_dir, 32, 4, SPLITS)
    tr = split_table(out_dir, "train")
    clf = make_probe(float(row.C), cw).fit(X["train"], cl(tr))
    te = split_table(out_dir, "test")
    path = out_dir / "predictions" / f"vit_probe_{spec}__test.csv"
    path.parent.mkdir(exist_ok=True)
    pd.DataFrame({"filename": te.filename, "pred": clf.predict(X["test"])}).to_csv(
        path, index=False)
    print(f"Wrote {path}")


def report(out_dir: Path) -> None:
    att = attributes(out_dir)
    print("test images:", att.light.value_counts().to_dict(), att["size"].value_counts().to_dict())
    rows = []
    for f in sorted((out_dir / "predictions").glob("*__test.csv")):
        method = f.name.split("__")[0]
        df = att.merge(pd.read_csv(f), on="filename", how="left")
        assert df.pred.notna().all(), f"{f} is missing test images"
        row = {"method": method, "all": comp_f1(df.truth, df.pred)}
        for col in ("light", "size"):
            for g, sub in df.groupby(col):
                row[g] = comp_f1(sub.truth, sub.pred)
        rows.append(row)
    res = pd.DataFrame(rows).set_index("method").round(4)
    counts = {g: int(n) for col in ("light", "size")
              for g, n in att[col].value_counts().items()}
    res.loc["(n images)"] = {"all": len(att), **counts}
    print(res.to_string())
    path = out_dir / "experiments" / "breakdown.csv"
    res.to_csv(path)
    print(f"Wrote {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["export-vit", "report"])
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--spec", default="dinov2_b448")
    args = p.parse_args()
    if args.step == "export-vit":
        export_vit(args.out_dir, args.spec)
    else:
        report(args.out_dir)


if __name__ == "__main__":
    main()
