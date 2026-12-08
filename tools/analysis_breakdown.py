"""Error breakdowns on the held-out test split (proposal section 6).

Per test image:
  night    infrared frame: mean HSV saturation of the original photo < 12/255
           (trail-camera IR images are effectively grayscale)
  size     deer box area / frame area: small < 0.10 <= medium < 0.30 <= large
           (same bins as the age-classification component's analysis)

Every output/predictions/<method>__test.csv (filename,pred with pred in the
3-class Kaggle label) is scored overall and per group with the Kaggle macro F1.

The metrics step reports, for the same prediction files, the full set of
classification metrics promised in the proposal (accuracy, precision, recall,
F1) for the 3-class label and for each binary task derived from it; runs that
differ only by seed (..._s<N>) are averaged (mean, sd). The team's ResNet18
baselines (single-task, shared split) are added from their saved outputs.

Usage:
  python tools/analysis_breakdown.py export-vit     # ViT probe test predictions
  python tools/analysis_breakdown.py report
  python tools/analysis_breakdown.py metrics        # -> experiments/full_metrics.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deep_learning"))
from deer_classifier import DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, photos_dir  # noqa: E402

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


TASK_DEF = {  # task -> (index in AGE_ANTLER label, positive/minority class)
    "age": (0, "YOUNG"), "antler": (1, "ANTLERED")}


def task_metrics(t, p, task: str) -> dict:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 f1_score, precision_score, recall_score)

    pos = TASK_DEF[task][1]
    return {f"{task}_acc": accuracy_score(t, p),
            f"{task}_bal_acc": balanced_accuracy_score(t, p),
            f"{task}_macro_f1": f1_score(t, p, average="macro", zero_division=0),
            f"{task}_{pos.lower()}_precision": precision_score(t, p, pos_label=pos, zero_division=0),
            f"{task}_{pos.lower()}_recall": recall_score(t, p, pos_label=pos, zero_division=0),
            f"{task}_{pos.lower()}_f1": f1_score(t, p, pos_label=pos, zero_division=0)}


def comp_metrics_full(t, p) -> dict:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    pr, rc, f1, _ = precision_recall_fscore_support(t, p, labels=COMP_CLASSES,
                                                    zero_division=0)
    row = {"comp_acc": accuracy_score(t, p), "comp_macro_precision": pr.mean(),
           "comp_macro_recall": rc.mean(), "comp_macro_f1": f1.mean()}
    for c, a, b, d in zip(COMP_CLASSES, pr, rc, f1):
        row.update({f"{c}_precision": a, f"{c}_recall": b, f"{c}_f1": d})
    for task, (i, _) in TASK_DEF.items():
        row.update(task_metrics([v.split("_")[i] for v in t],
                                [v.split("_")[i] for v in p], task))
    return row


def resnet_rows(root: Path) -> list:
    """ResNet18 baselines on the shared split (one task each, 3 seeds)."""
    import json

    rows = []
    for mode in ("full", "crop"):  # age: confusion matrix [[AA, AY], [YA, YY]]
        for f in sorted(root.glob(f"output/team/age_shared_s*/results_resnet18_{mode}.json")):
            cm = json.loads(f.read_text())["confusion_matrix_true_adult_young"]
            t = ["ADULT"] * (cm[0][0] + cm[0][1]) + ["YOUNG"] * (cm[1][0] + cm[1][1])
            p = (["ADULT"] * cm[0][0] + ["YOUNG"] * cm[0][1]
                 + ["ADULT"] * cm[1][0] + ["YOUNG"] * cm[1][1])
            rows.append({"method": f"resnet18_age_{mode}_{f.parent.name[-3:]}",
                         **task_metrics(t, p, "age")})
    for mode, tag in (("full", "full"), ("gt_crop", "crop")):
        for d in sorted(root.glob("output/team/antler_shared_s*")):
            f = d / f"resnet18_{mode}_antler"
            if not (f / "results.json").exists():
                continue
            thr = json.loads((f / "results.json").read_text())["threshold"]
            pr = pd.read_csv(f / "test_preds.csv")
            lab = lambda v: np.where(v, "ANTLERED", "ANTLERLESS")
            rows.append({"method": f"resnet18_antler_{tag}_{d.name[-3:]}",
                         **task_metrics(lab(pr.label > 0.5), lab(pr.prob > thr), "antler")})
    return rows


def full_metrics(out_dir: Path) -> pd.DataFrame:
    import re

    test = pd.read_csv(out_dir / "test.csv")
    truth = dict(zip(test.filename, comp_labels(test)))
    rows = []
    for f in sorted((out_dir / "predictions").glob("*__test.csv")):
        pred = pd.read_csv(f)
        assert len(pred) == len(test) and set(pred.filename) == set(truth), f
        rows.append({"method": f.name.split("__")[0],
                     **comp_metrics_full([truth[x] for x in pred.filename],
                                         list(pred.pred))})
    rows += resnet_rows(out_dir.parent)
    df = pd.DataFrame(rows)
    df["group"] = [re.sub(r"_s\d+$", "", m) for m in df.method]
    num = df.columns.drop(["method", "group"])
    g = df.groupby("group", sort=False)
    out = g[num].mean().round(4)
    sd = g[num].std().round(4).add_suffix("_sd")
    out = out.join(sd).assign(n_seeds=g.size())
    out = out[[c for c in out.columns if not (c.endswith("_sd") and out[c].isna().all())]]
    path = out_dir / "experiments" / "full_metrics.csv"
    out.to_csv(path)
    show = ["n_seeds", "comp_acc", "comp_macro_precision", "comp_macro_recall",
            "comp_macro_f1", "age_acc", "age_young_precision", "age_young_recall",
            "antler_acc", "antler_antlered_precision", "antler_antlered_recall"]
    print(out[show].to_string())
    print(f"Wrote {path}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["export-vit", "report", "metrics"])
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--spec", default="dinov2_b448")
    args = p.parse_args()
    if args.step == "export-vit":
        export_vit(args.out_dir, args.spec)
    elif args.step == "metrics":
        full_metrics(args.out_dir)
    else:
        report(args.out_dir)


if __name__ == "__main__":
    main()
