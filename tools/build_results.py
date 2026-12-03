"""Collect every experiment into results/ (CSVs) and RESULTS.md.

All numbers are on the shared camera-grouped split (splits/team_split.csv):
models/settings are selected on val; "test" is the 748-image held-out split.
Reads output/ (gitignored); writes small, committable summaries.

Usage: python tools/build_results.py
"""

import json
import shutil
import statistics as st
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "output"
E = O / "experiments"
R = ROOT / "results"
COMP = ["ADULT_ANTLERED", "ADULT_ANTLERLESS", "YOUNG_ANTLERLESS"]


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


def pm(values, nd=3) -> str:
    values = list(values)
    if len(values) == 1:
        return f"{values[0]:.{nd}f}"
    return f"{st.mean(values):.{nd}f} ± {st.stdev(values):.{nd}f}"


def score_preds(name: str) -> dict:
    """Kaggle F1 + per-task balanced accuracy from a predictions file."""
    from sklearn.metrics import balanced_accuracy_score, f1_score

    test = pd.read_csv(O / "test.csv")
    pred = test[["filename"]].merge(pd.read_csv(O / "predictions" / f"{name}__test.csv"))
    truth = (test.age_status.str.upper() + "_" + test.antler_status.str.upper()).to_numpy()
    p = pred.pred.to_numpy()
    out = {"f1": f1_score(truth, p, labels=COMP, average="macro", zero_division=0)}
    for task, i in (("age", 0), ("antler", 1)):
        out[task] = balanced_accuracy_score([t.split("_")[i] for t in truth],
                                            [x.split("_")[i] for x in p])
    return out


def resnet_age(mode: str) -> tuple:
    f1s, bals = [], []
    for s in (42, 43, 44):
        r = json.loads((O / "team" / f"age_shared_s{s}" /
                        f"results_resnet18_{mode}.json").read_text())
        (a, b), (c, d) = r["confusion_matrix_true_adult_young"]
        f1s.append(r["test_macro_f1"])
        bals.append((a / (a + b) + d / (c + d)) / 2)
    return pm(bals), pm(f1s)


def main() -> None:
    R.mkdir(exist_ok=True)
    for f in ["compare.csv", "sweep_crop.csv", "final_ensemble.csv", "vit_probe.csv",
              "vit_probe3.csv", "vit_finetune.csv", "classical.csv",
              "detected_crops.csv", "breakdown.csv", "yolo_detector_test.json"]:
        shutil.copy(E / f, R / f)
    for f in ["tune_val.csv", "final_test.csv"]:
        shutil.copy(O / "team/detection/tune" / f, R / f"haar_{f}")
    for f in ["tune_val.csv", "final_test_hn1.csv", "OVERRIDE.md"]:
        shutil.copy(O / "team/detection/tune/hardneg_override" / f,
                    R / f"haar_hardneg_override_{f}")
    full = json.loads((O / "team/detection/shared_final/metrics.json").read_text())
    (R / "haar_shared_kaggle_final_metrics.json").write_text(json.dumps(
        {k: v for k, v in full.items() if not isinstance(v, (list, dict))}, indent=1))
    shutil.copy(O / "team/detection_original/final/final_summary.json",
                R / "haar_original_protocol_rerun_summary.json")

    probe = pd.read_csv(E / "vit_probe3.csv").set_index("spec")
    ft = pd.read_csv(E / "vit_finetune.csv")
    ft = ft[(ft.task == "comp") & (ft.res == 448)]
    cls = pd.read_csv(E / "classical.csv").set_index(["variant", "features"])
    det = pd.read_csv(E / "detected_crops.csv").set_index(["detector", "classifier"])

    # ---- Table 1: proposal's input comparison x method family
    rows = []

    def add(method, family, inp, f1, age, antler, note=""):
        rows.append({"Method": method, "Family": family, "Input": inp,
                     "Kaggle F1": f1, "Age bal. acc": age,
                     "Antler bal. acc": antler, "Notes": note})

    for v, name in (("full", "Full frame"), ("crop", "GT crop")):
        c = cls.loc[(v, "sift+canny")]
        add("Dense SIFT BoVW + Canny edge hist. + linear SVM", "Classical", name,
            f"{c.test_comp_f1:.3f}", f"{c.test_age_bal_acc:.3f}",
            f"{c.test_antler_bal_acc:.3f}")
    for det_name, label in (("haar", "Haar-detected crop"),
                            ("haar_tuned", "Haar (tuned)-detected crop"),
                            ("haar_hardneg_override", "Haar (hard-neg, override)-detected crop")):
        d = det.loc[(det_name, "vit_probe_dinov2_b448")]
        add("DINOv2-B/448 frozen + logistic (3-class)", "Classical detector + deep classifier",
            label, f"{d.comp_f1:.3f}", f"{d.age_bal_acc:.3f}", f"{d.antler_bal_acc:.3f}",
            f"mean IoU {d.mean_iou:.2f}")
    for variant, name in (("raw", "Full frame (center-cropped by Ultralytics)"),
                          ("full", "Full frame (letterboxed)"), ("crop", "GT crop")):
        s = score_preds(f"yolo_cls_n224_{variant}")
        add("YOLO11n-cls, separate age/antler models", "Deep (CNN)", name,
            f"{s['f1']:.3f}", f"{s['age']:.3f}", f"{s['antler']:.3f}", "seed 0, 50 ep, 224 px")
    for det_name, label in (("gt", "GT crop"), ("yolo", "YOLO-detected crop")):
        d = det.loc[(det_name, "yolo_cls_ensemble")]
        add("YOLO11-cls tuned 3-seed ensembles", "Deep (CNN)", label, f"{d.comp_f1:.3f}",
            f"{d.age_bal_acc:.3f}", f"{d.antler_bal_acc:.3f}",
            "age m224 / antler s320, AdamW, 100 ep")
    for v, name in (("full", "Full frame"), ("crop", "GT crop")):
        add("ResNet18 fine-tune (age only; J. Yan)", "Deep (CNN)", name, "-",
            resnet_age(v)[0], "-", f"age macro-F1 {resnet_age(v)[1]}; 3 seeds")
    p_full, p_crop = probe.loc["dinov2_b448@full"], probe.loc["dinov2_b448"]
    for p, name in ((p_full, "Full frame (letterboxed)"), (p_crop, "GT crop")):
        add("DINOv2-B/448 frozen + logistic (3-class)", "Deep (ViT)", name,
            f"{p.test_comp_f1:.3f}", f"{p.test_age_bal_acc:.3f}",
            f"{p.test_antler_bal_acc:.3f}", "no fine-tuning")
    d = det.loc[("yolo", "vit_probe_dinov2_b448")]
    add("DINOv2-B/448 frozen + logistic (3-class)", "Deep (ViT)", "YOLO-detected crop",
        f"{d.comp_f1:.3f}", f"{d.age_bal_acc:.3f}", f"{d.antler_bal_acc:.3f}",
        f"mean IoU {d.mean_iou:.2f}; fully automatic")
    for b, name in (("dinov2_b448", "DINOv2-B/448"), ("eva02_b448", "EVA-02-B/448")):
        g = ft[ft.backbone == b]
        add(f"{name} full fine-tune (3-class)", "Deep (ViT)", "GT crop",
            pm(g.test_comp_f1), pm(g.test_age_bal_acc), pm(g.test_antler_bal_acc),
            "3 seeds, 12 ep")
    t1 = pd.DataFrame(rows)

    # ---- Table 2: detectors
    yd = json.loads((E / "yolo_detector_test.json").read_text())
    haar_base = json.loads((O / "team/detection/shared_final/metrics.json").read_text())
    hf = pd.read_csv(O / "team/detection/tune/final_test.csv").iloc[-1]
    hn = pd.read_csv(O / "team/detection/tune/hardneg_override/final_test_hn1.csv").iloc[0]
    t2 = pd.DataFrame([
        {"Detector": "Haar + linear SVM, their kaggle_final config (Y. Yang)",
         "AP@0.5": f"{haar_base['ap_at_iou']:.3f}", "Precision": f"{haar_base['precision']:.3f}",
         "Recall": f"{haar_base['recall']:.3f}", "s/image (CPU)": f"{haar_base['mean_seconds_per_image']:.2f}"},
        {"Detector": "Haar + linear SVM, tuned on val (128 neg/img, side 640, C 0.1)",
         "AP@0.5": f"{hf.ap50:.3f}", "Precision": f"{hf.precision:.3f}",
         "Recall": f"{hf.recall:.3f}", "s/image (CPU)": f"{hf.s_per_image:.2f}"},
        {"Detector": "Haar + linear SVM + hard negatives (SEPARATE: guard overridden)",
         "AP@0.5": f"{hn.ap50:.3f}", "Precision": f"{hn.precision:.3f}",
         "Recall": f"{hn.recall:.3f}", "s/image (CPU)": "-"},
        {"Detector": "YOLO11s single-class deer detector",
         "AP@0.5": f"{yd['map50']:.3f}", "Precision": f"{yd['precision']:.3f}",
         "Recall": f"{yd['recall']:.3f}", "s/image (CPU)": "- (GPU)"},
    ])

    # ---- Table 3: breakdown
    bd = pd.read_csv(E / "breakdown.csv").set_index("method")
    keep = ["classical_sift+canny_crop", "yolo_cls_ensemble_det-gt",
            "vit_probe_dinov2_b448", "vit_probe_dinov2_b448_det-yolo",
            "vit_probe_dinov2_b448_det-haar_tuned", "(n images)"]
    t3 = bd.loc[[k for k in keep if k in bd.index]].reset_index()

    text = f"""# Results: Snapshot Wisconsin "Oh Deer" (CS 566)

Generated by `tools/build_results.py` from `output/` (raw runs are gitignored;
copies of the summary CSVs are in [results/](results/)).

**Protocol.** One shared camera-grouped split ([splits/team_split.csv](splits/team_split.csv)):
3360 train / 772 val / 748 test images, no camera in more than one split.
Every model and setting is chosen on **val**; all numbers below are on the
**748-image held-out test**. "Kaggle F1" is the competition metric: macro F1
over ADULT_ANTLERED / ADULT_ANTLERLESS / YOUNG_ANTLERLESS. GT boxes are the
dataset's provided boxes (consistent with MegaDetector output, conf >= 0.95).

## 1. Classical vs deep, and full frame vs GT crop vs detected crop

{md(t1)}

## 2. Deer detectors (test split, IoU 0.5)

{md(t2)}

The hard-negative row overrides the detection pipeline's annotation-completeness
guard in a separate script ([results/haar_hardneg_override_OVERRIDE.md](results/haar_hardneg_override_OVERRIDE.md));
some mined negatives may be unlabelled deer.

## 3. Where models fail (Kaggle F1 by condition, test split)

{md(t3)}

## 4. Reproductions of team members' original experiments

| Component | Metric | Reported | Re-run here |
|---|---|---|---|
| Age ResNet18, GT crop (image-level split, seed 42) | test macro-F1 | 0.828 | 0.825 |
| Age ResNet18, full image (same split) | test macro-F1 | 0.824 | 0.794 |
| Haar + SVM final protocol (their camera split) | test TP / FP / FN, F1 | 32 / 257 / 243, 0.113 | 32 / 257 / 243, 0.113 |

The image-level split lets photos from the same camera appear in train and
test; on the camera-grouped split the full-image age model drops to
{resnet_age('full')[1]} macro-F1 (3 seeds) and cropping becomes a clear gain.

## 5. Key findings

1. **Deep >> classical** for attribute classification: best ViT {pm(ft[ft.backbone=='eva02_b448'].test_comp_f1)} vs
   SIFT+Canny {cls.loc[('crop','sift+canny')].test_comp_f1:.3f} Kaggle F1.
2. **Cropping to the deer helps every method** (classical, ResNet18, YOLO-cls, ViT).
3. **A good detector costs ~nothing**: DINOv2 probe {p_crop.test_comp_f1:.3f} on GT crops vs
   {det.loc[('yolo','vit_probe_dinov2_b448')].comp_f1:.3f} on YOLO-detected crops, so the pipeline runs end to end without provided boxes.
4. **Localization quality drives accuracy**: with Haar boxes, F1 is ~0.31-0.36
   when the box misses the deer (IoU 0) and ~0.65-0.72 once IoU >= 0.5; the
   top IoU bin has few images (17-35), so finer trends are noisy
   (results/detected_crops.csv).
5. **Night IR and small deer are hardest for the deep models** (about 0.12-0.14
   lower Kaggle F1 for the ViT probe); the classical and Haar pipelines are
   uniformly weak and do not show the same pattern (Section 3).
"""
    (ROOT / "RESULTS.md").write_text(text)
    t1.to_csv(R / "summary_methods.csv", index=False)
    t2.to_csv(R / "summary_detectors.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
