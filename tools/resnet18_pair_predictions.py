"""3-class predictions from the two ResNet18 baselines, scored like every other method.

The age (J. Yan) and antler (J. Chen) ResNet18s are single-task models, so on
their own they have no 3-class competition F1. For each shared-split seed
(42, 43, 44) and input (full frame, GT crop) this script pairs the two models:

  age     per-image predictions from the saved shared-split checkpoint, made with
          their own inference class (predict_age.AgeClassifier: same box
          rounding and 224x224 preprocessing as training). They must reproduce
          the confusion matrix saved at training time, or the script stops.
  antler  per-image probabilities saved by their train.py, with the decision
          threshold their train.py chose on val.

The two labels are joined as AGE_ANTLER, the same rule the YOLO11-cls pipeline
uses. A YOUNG + ANTLERED pair is not a competition class and counts as wrong.

Outputs: output/predictions/resnet18_pair_{full,crop}_s{seed}__test.csv (scored
by tools/analysis_breakdown.py) and the age predictions in
output/team/age_shared_s{seed}/test_preds_{mode}.csv.

Usage: python tools/resnet18_pair_predictions.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baselines" / "age_classification"))
sys.path.insert(0, str(ROOT / "deep_learning"))

from deer_classifier import DEFAULT_DATA_DIR, photos_dir  # noqa: E402
from predict_age import AgeClassifier  # noqa: E402

OUT = ROOT / "output"
TEAM = OUT / "team"
SEEDS = (42, 43, 44)
MODES = {"full": "full", "crop": "gt_crop"}  # age mode -> antler mode


def age_predictions(seed: int, mode: str, test: pd.DataFrame) -> pd.Series:
    import torch
    from PIL import Image

    path = TEAM / f"age_shared_s{seed}" / f"test_preds_{mode}.csv"
    if path.exists():
        return pd.read_csv(path).set_index("filename").pred
    clf = AgeClassifier(TEAM / f"age_shared_s{seed}" / f"age_resnet18_{mode}.pt",
                        device="cuda" if torch.cuda.is_available() else "cpu")
    src = photos_dir(DEFAULT_DATA_DIR)
    preds = []
    for r in test.itertuples():
        with Image.open(src / r.filename) as im:
            kw = ({"bbox_norm_xywh": (r.bbox_origin_x, r.bbox_origin_y,
                                      r.bbox_width, r.bbox_height)}
                  if mode == "crop" else {})
            preds.append(clf.predict_pil(im, mode=mode, **kw)["prediction"])
    pred = pd.Series(preds, index=test.filename, name="pred")
    # must match the confusion matrix their training script saved
    saved = json.loads((TEAM / f"age_shared_s{seed}" /
                        f"results_resnet18_{mode}.json").read_text())
    cm = pd.crosstab(test.age_status.str.upper().values, pred.values).reindex(
        index=["ADULT", "YOUNG"], columns=["ADULT", "YOUNG"], fill_value=0)
    if cm.values.tolist() != saved["confusion_matrix_true_adult_young"]:
        raise SystemExit(f"age s{seed} {mode}: predictions do not reproduce the saved "
                         f"confusion matrix {saved['confusion_matrix_true_adult_young']} "
                         f"(got {cm.values.tolist()})")
    pred.reset_index().to_csv(path, index=False)
    return pred


def antler_predictions(seed: int, mode: str) -> pd.Series:
    d = TEAM / f"antler_shared_s{seed}" / f"resnet18_{mode}_antler"
    thr = json.loads((d / "results.json").read_text())["threshold"]
    p = pd.read_csv(d / "test_preds.csv")
    return pd.Series(["ANTLERED" if x > thr else "ANTLERLESS" for x in p.prob],
                     index=p.filename)


def main() -> None:
    test = pd.read_csv(OUT / "test.csv")
    for seed in SEEDS:
        for age_mode, antler_mode in MODES.items():
            age = age_predictions(seed, age_mode, test)
            ant = antler_predictions(seed, antler_mode)
            pred = [f"{age[f]}_{ant[f]}" for f in test.filename]
            out = OUT / "predictions" / f"resnet18_pair_{age_mode}_s{seed}__test.csv"
            pd.DataFrame({"filename": test.filename, "pred": pred}).to_csv(out, index=False)
            bad = sum(p == "YOUNG_ANTLERED" for p in pred)
            print(f"s{seed} {age_mode}: age matches saved confusion matrix; "
                  f"{bad} YOUNG_ANTLERED predictions; wrote {out.name}", flush=True)


if __name__ == "__main__":
    main()
