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


def resnet_antler(mode: str) -> tuple:
    """Antler ResNet18 (J. Chen) on the shared split: (bal. acc, macro-F1), 3 seeds."""
    from sklearn.metrics import balanced_accuracy_score, f1_score

    bals, f1s = [], []
    for s in (42, 43, 44):
        d = O / "team" / f"antler_shared_s{s}" / f"resnet18_{mode}_antler"
        thr = json.loads((d / "results.json").read_text())["threshold"]
        p = pd.read_csv(d / "test_preds.csv")
        y, yh = p.label > 0.5, p.prob > thr
        bals.append(balanced_accuracy_score(y, yh))
        f1s.append(f1_score(y, yh, average="macro"))
    return pm(bals), pm(f1s)


def antler_original() -> dict:
    from sklearn.metrics import f1_score

    out = {}
    for mode in ("full", "gt_crop"):
        d = O / "team" / "antler_original_run" / f"resnet18_{mode}_antler"
        thr = json.loads((d / "results.json").read_text())["threshold"]
        p = pd.read_csv(d / "test_preds.csv")
        out[mode] = f1_score(p.label > 0.5, p.prob > thr, average="macro")
    return out


FM_LABELS = {  # full_metrics.csv group -> row label
    "classical_sift+canny_full": "SIFT+Canny SVM, full frame",
    "classical_sift+canny_crop": "SIFT+Canny SVM, GT crop",
    "classical_sift+canny_det-yolo": "SIFT+Canny SVM, YOLO-detected crop",
    "classical_sift+canny_det-haar_tuned": "SIFT+Canny SVM, Haar (tuned)-detected crop",
    "resnet18_pair_full": "ResNet18 age + antler pair, full frame",
    "resnet18_pair_crop": "ResNet18 age + antler pair, GT crop",
    "yolo_cls_n224_full": "YOLO11n-cls, full frame (letterboxed)",
    "yolo_cls_n224_crop": "YOLO11n-cls, GT crop",
    "yolo_cls_pair_s0_det-gt": "YOLO11-cls tuned, single pair, GT crop",
    "yolo_cls_ensemble_det-gt": "YOLO11-cls tuned ensembles, GT crop",
    "yolo_cls_ensemble_det-yolo": "YOLO11-cls tuned ensembles, YOLO-detected crop",
    "vit_probe_dinov2_b448": "DINOv2-B/448 probe, GT crop",
    "vit_probe_dinov2_b448_det-yolo": "DINOv2-B/448 probe, YOLO-detected crop",
    "vit_probe_dinov2_b448_det-haar_tuned": "DINOv2-B/448 probe, Haar (tuned)-detected crop",
    "vit_ft_dinov2_b448": "DINOv2-B/448 fine-tuned, GT crop",
    "vit_ft_eva02_b448": "EVA-02-B/448 fine-tuned, GT crop",
}


def fm(row, col, nd=3) -> str:
    v = row.get(col)
    if v is None or pd.isna(v):
        return "-"
    sd = row.get(f"{col}_sd")
    return f"{v:.{nd}f}" + (f" ± {sd:.{nd}f}" if sd is not None and not pd.isna(sd) else "")


def full_metric_tables() -> tuple:
    f = pd.read_csv(E / "full_metrics.csv").set_index("group")
    f = f.loc[[g for g in FM_LABELS if g in f.index]]
    comp, task = [], []
    for g, r in f.iterrows():
        r = r.to_dict()
        if not pd.isna(r.get("comp_acc")):
            comp.append({"Method": FM_LABELS[g], "Acc": fm(r, "comp_acc"),
                         "Macro P": fm(r, "comp_macro_precision"),
                         "Macro R": fm(r, "comp_macro_recall"),
                         "Macro F1": fm(r, "comp_macro_f1"),
                         **{f"{n} P / R": f"{r[f'{c}_precision']:.2f} / {r[f'{c}_recall']:.2f}"
                            for n, c in zip(("Buck", "Doe", "Fawn"), COMP)}})
        task.append({"Method": FM_LABELS[g],
                     "Age acc": fm(r, "age_acc"), "Young P": fm(r, "age_young_precision"),
                     "Young R": fm(r, "age_young_recall"), "Young F1": fm(r, "age_young_f1"),
                     "Antler acc": fm(r, "antler_acc"),
                     "Antlered P": fm(r, "antler_antlered_precision"),
                     "Antlered R": fm(r, "antler_antlered_recall"),
                     "Antlered F1": fm(r, "antler_antlered_f1")})
    return pd.DataFrame(comp), pd.DataFrame(task)


def speed_table(det, yd, hf) -> pd.DataFrame:
    sp = pd.read_csv(E / "speed.csv")
    f1 = pd.read_csv(E / "full_metrics.csv").set_index("group")
    ft = pd.read_csv(E / "vit_finetune.csv")
    ft = ft[(ft.task == "comp") & (ft.res == 448)]
    acc = {
        "YOLO11s deer detector": f"AP@0.5 {yd['map50']:.3f}",
        "Haar + linear SVM detector (tuned)": f"AP@0.5 {hf.ap50:.3f}",
        "YOLO11-cls ensembles (3x m-224 age + 3x s-320 antler)": f"{det.loc[('gt', 'yolo_cls_ensemble')].comp_f1:.3f}",
        "YOLO11-cls single pair (1x age + 1x antler)": f"{f1.loc['yolo_cls_pair_s0_det-gt', 'comp_macro_f1']:.3f}"
        if "yolo_cls_pair_s0_det-gt" in f1.index else "-",
        "ResNet18 pair (age + antler)": fm(f1.loc["resnet18_pair_crop"].to_dict(), "comp_macro_f1"),
        "DINOv2-B/448 frozen + logistic probe": f"{f1.loc['vit_probe_dinov2_b448', 'comp_macro_f1']:.3f}",
        "DINOv2-B/448 fine-tuned": pm(ft[ft.backbone == "dinov2_b448"].test_comp_f1),
        "EVA-02-B/448 fine-tuned": pm(ft[ft.backbone == "eva02_b448"].test_comp_f1),
        "Dense SIFT + Canny + linear SVM (classical)": f"{f1.loc['classical_sift+canny_crop', 'comp_macro_f1']:.3f}",
        "YOLO11s detector -> DINOv2-B/448 probe": f"{det.loc[('yolo', 'vit_probe_dinov2_b448')].comp_f1:.3f}",
        "YOLO11s detector -> YOLO11-cls ensembles": f"{det.loc[('yolo', 'yolo_cls_ensemble')].comp_f1:.3f}",
    }
    def v(x, nd=1):
        return "-" if pd.isna(x) else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))
    return pd.DataFrame([{
        "Component": r.component.replace(" -> ", ", then "), "Stage": r.stage,
        "Test score": acc.get(r.component, "-"),
        "Params (M)": v(r.params_M, 2), "Weights (MB)": v(r.weights_MB),
        "GPU ms/img (bs 1)": v(r.gpu_ms_bs1), "GPU img/s (bs 32)": v(r.gpu_img_s_bs32),
        "GPU mem MB (bs 32)": v(r.gpu_peak_MB_bs32, 0), "CPU ms/img": v(r.cpu_ms_bs1),
        "Notes": r.note} for r in sp.itertuples()]), sp.hardware.iloc[0]


def bbox_table() -> pd.DataFrame:
    a = pd.read_csv(O / "team" / "age_bbox_summary.csv").set_index("condition")
    rep_ = pd.read_csv(ROOT / "baselines/age_classification/"
                       "bbox_perturbation_results/summary.csv",
                       encoding="utf-8-sig").set_index("condition")
    return pd.DataFrame([{
        "Box": c, "Mean IoU vs GT": f"{r.mean_gt_iou_mean:.2f}",
        "Macro-F1 (shared, 3 seeds)": f"{r.macro_f1_mean:.3f} ± {r.macro_f1_std:.3f}",
        "ΔF1 vs GT (shared)": f"{r.delta_macro_f1_mean:+.3f} ± {r.delta_macro_f1_std:.3f}",
        "Young recall (shared)": f"{r.young_recall_mean:.3f} ± {r.young_recall_std:.3f}",
        "ΔF1, image-level split: reported / re-run":
            f"{rep_.loc[c, 'delta_macro_f1']:+.3f} / {r.original_split_delta_macro_f1:+.3f}"}
        for c, r in a.iterrows()])


def main() -> None:
    R.mkdir(exist_ok=True)
    for f in ["compare.csv", "sweep_crop.csv", "final_ensemble.csv", "vit_probe.csv",
              "vit_probe3.csv", "vit_finetune.csv", "classical.csv",
              "detected_crops.csv", "breakdown.csv", "yolo_detector_test.json",
              "full_metrics.csv", "speed.csv", "yolo_detector_ohdeer_metrics.json"]:
        shutil.copy(E / f, R / f)
    shutil.copy(O / "team" / "age_bbox_summary.csv", R / "age_bbox_perturbation_shared.csv")
    import subprocess
    import sys
    ant = subprocess.run([sys.executable, str(ROOT / "tools/run_antler_shared.py"), "summary"],
                         capture_output=True, text=True, check=True).stdout
    (R / "antler_resnet18_runs.txt").write_text(ant)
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

    # ---- Table 1: proposal's input comparison x method family. Every row is
    # scored from its per-image test predictions by tools/analysis_breakdown.py
    # (full_metrics.csv), so all methods share one metric implementation.
    fmx = pd.read_csv(E / "full_metrics.csv").set_index("group")
    iou = lambda d, c: f"mean IoU {det.loc[(d, c)].mean_iou:.2f}"
    sift, vit = "Dense SIFT BoVW + Canny edge hist. + linear SVM", "DINOv2-B/448 frozen + logistic (3-class)"
    t1_rows = [
        ("classical_sift+canny_full", sift, "Classical", "Full frame", ""),
        ("classical_sift+canny_crop", sift, "Classical", "GT crop", ""),
        ("classical_sift+canny_det-haar_tuned", sift, "Classical (detector + classifier)",
         "Haar (tuned)-detected crop", iou("haar_tuned", "classical_sift+canny")),
        ("classical_sift+canny_det-yolo", sift, "Deep detector + classical classifier",
         "YOLO-detected crop", iou("yolo", "classical_sift+canny")),
        ("vit_probe_dinov2_b448_det-haar", vit, "Classical detector + deep classifier",
         "Haar-detected crop", iou("haar", "vit_probe_dinov2_b448")),
        ("vit_probe_dinov2_b448_det-haar_tuned", vit, "Classical detector + deep classifier",
         "Haar (tuned)-detected crop", iou("haar_tuned", "vit_probe_dinov2_b448")),
        ("vit_probe_dinov2_b448_det-haar_hardneg_override", vit,
         "Classical detector + deep classifier", "Haar (hard-neg, override)-detected crop",
         iou("haar_hardneg_override", "vit_probe_dinov2_b448")),
        ("resnet18_pair_full", "ResNet18 age (J. Yan) + ResNet18 antler (J. Chen)",
         "Deep (CNN)", "Full frame", "two single-task models; 3 seeds"),
        ("resnet18_pair_crop", "ResNet18 age (J. Yan) + ResNet18 antler (J. Chen)",
         "Deep (CNN)", "GT crop", "two single-task models; 3 seeds"),
        ("yolo_cls_n224_raw", "YOLO11n-cls, separate age/antler models", "Deep (CNN)",
         "Full frame (center-cropped by Ultralytics)", "seed 0, 50 ep, 224 px"),
        ("yolo_cls_n224_full", "YOLO11n-cls, separate age/antler models", "Deep (CNN)",
         "Full frame (letterboxed)", "seed 0, 50 ep, 224 px"),
        ("yolo_cls_n224_crop", "YOLO11n-cls, separate age/antler models", "Deep (CNN)",
         "GT crop", "seed 0, 50 ep, 224 px"),
        ("yolo_cls_ensemble_det-gt", "YOLO11-cls tuned 3-seed ensembles", "Deep (CNN)",
         "GT crop", "age m224 / antler s320, AdamW, 100 ep"),
        ("yolo_cls_ensemble_det-yolo", "YOLO11-cls tuned 3-seed ensembles", "Deep (CNN)",
         "YOLO-detected crop", "age m224 / antler s320, AdamW, 100 ep"),
        ("vit_probe_dinov2_b448_full", vit, "Deep (ViT)", "Full frame (letterboxed)",
         "no fine-tuning"),
        ("vit_probe_dinov2_b448", vit, "Deep (ViT)", "GT crop", "no fine-tuning"),
        ("vit_probe_dinov2_b448_det-yolo", vit, "Deep (ViT)", "YOLO-detected crop",
         iou("yolo", "vit_probe_dinov2_b448") + "; no provided boxes"),
        ("vit_ft_dinov2_b448", "DINOv2-B/448 full fine-tune (3-class)", "Deep (ViT)",
         "GT crop", "3 seeds, 12 ep"),
        ("vit_ft_eva02_b448", "EVA-02-B/448 full fine-tune (3-class)", "Deep (ViT)",
         "GT crop", "3 seeds, 12 ep"),
    ]
    t1 = pd.DataFrame([{
        "Method": m, "Family": fam, "Input": inp,
        "Kaggle F1": fm(fmx.loc[g].to_dict(), "comp_macro_f1"),
        "Age macro F1": fm(fmx.loc[g].to_dict(), "age_macro_f1"),
        "Antler macro F1": fm(fmx.loc[g].to_dict(), "antler_macro_f1"),
        "Notes": note} for g, m, fam, inp, note in t1_rows])
    p_crop = probe.loc["dinov2_b448"]

    # ---- Table 2: detectors
    # YOLO detector scored with the Haar pipeline's own metric code
    # (tools/yolo_detector_shared_metrics.py), so all rows are computed the same way
    ydm = json.loads((E / "yolo_detector_ohdeer_metrics.json").read_text())["conf_0.25"]
    yd = {"map50": ydm["ap_at_iou"], "precision": ydm["precision"], "recall": ydm["recall"]}
    yu = json.loads((E / "yolo_detector_test.json").read_text())  # Ultralytics' own numbers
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
        {"Detector": "Haar + linear SVM + hard negatives (separate experiment, check turned off)",
         "AP@0.5": f"{hn.ap50:.3f}", "Precision": f"{hn.precision:.3f}",
         "Recall": f"{hn.recall:.3f}", "s/image (CPU)": "-"},
        {"Detector": "YOLO11s single-class deer detector",
         "AP@0.5": f"{yd['map50']:.3f}", "Precision": f"{yd['precision']:.3f}",
         "Recall": f"{yd['recall']:.3f}",
         "s/image (CPU)": f"{pd.read_csv(E / 'speed.csv').set_index('component').loc['YOLO11s deer detector', 'cpu_ms_bs1'] / 1e3:.3f} (8 threads; 0.003 on GPU)"},
    ])

    comp_t, task_t = full_metric_tables()
    spd, hardware = speed_table(det, yd, hf)
    bbox = bbox_table()
    ao = antler_original()

    # ---- Table 3: breakdown
    bd = pd.read_csv(E / "breakdown.csv").set_index("method")
    keep = ["classical_sift+canny_crop", "yolo_cls_ensemble_det-gt",
            "vit_probe_dinov2_b448", "vit_probe_dinov2_b448_det-yolo",
            "vit_probe_dinov2_b448_det-haar_tuned", "(n images)"]
    t3 = bd.loc[[k for k in keep if k in bd.index]].reset_index()

    text = f"""# Results: Snapshot Wisconsin "Oh Deer" (CS 566)

Generated by `tools/build_results.py` from `output/` (raw runs are gitignored;
copies of the summary CSVs are in [results/](results/)).

All components use one shared split, grouped by camera
([splits/team_split.csv](splits/team_split.csv)): 3,360 train, 772 val and
748 test images, with no camera in more than one split. Models and settings
are chosen on val, and every number below is on the 748-image test split.
"Kaggle F1" is the competition metric, macro F1 over ADULT_ANTLERED,
ADULT_ANTLERLESS and YOUNG_ANTLERLESS. GT boxes are the boxes provided with
the dataset, which match MegaDetector output (confidence at least 0.95).

## 1. Classical vs deep, and full frame vs GT crop vs detected crop

{md(t1)}

Every component, including the three team members' baselines, is trained and
tested on this split. Their original protocols are reproduced in section 7.

## 2. Accuracy, precision and recall (test split)

3-class label. Buck is ADULT_ANTLERED, doe is ADULT_ANTLERLESS and fawn is
YOUNG_ANTLERLESS. Macro is the unweighted mean over the three classes.

{md(comp_t)}

Per task. Age and antler predictions are taken from the 3-class prediction
(for the ResNet18 rows, from the age and antler models of the pair). The
minority classes, young and antlered, are the positive class.

{md(task_t)}

Runs with several seeds show mean ± sd over 3 seeds. Per-class numbers for
every method are in [results/full_metrics.csv](results/full_metrics.csv).

## 3. Deer detectors (test split, IoU 0.5)

{md(t2)}

All rows are scored with the Haar pipeline's own metric code
(`ohdeer.pipeline.detection_metrics`): one-to-one matching at IoU 0.5 and
all-points interpolated AP. Precision and recall are at the Haar SVM's score
threshold of 0 and at YOLO confidence 0.25. Ultralytics' own evaluation of the
YOLO detector gives mAP50 {yu['map50']:.3f}, precision {yu['precision']:.3f} and recall {yu['recall']:.3f}.

The hard-negative row comes from a separate script that turns off the detection
pipeline's check on annotation completeness
([results/haar_hardneg_override_OVERRIDE.md](results/haar_hardneg_override_OVERRIDE.md)).
Some of the mined negatives may be unlabelled deer.

## 4. Speed and efficiency

Hardware: {hardware}. Deep models run on 8 CPU threads; the classical
features and the Haar detector use one core per image. Deep-model times are
the forward pass on an already preprocessed image (fp16 on GPU), including the
horizontal-flip pass where the evaluated model uses one. Pipeline rows are
timed per photo from the original JPEG on disk, covering decoding, detection,
cropping and classification. The test score is Kaggle macro F1 for classifiers
and pipelines and AP@0.5 for detectors. Script:
[tools/benchmark_speed.py](tools/benchmark_speed.py).

{md(spd)}

## 5. Where models fail (Kaggle F1 by condition, test split)

{md(t3)}

## 6. Sensitivity to bounding-box errors (age ResNet18, J. Yan)

The age ResNet18 trained on GT crops is evaluated, without retraining, on
deliberately wrong boxes: padded on each side by 10% or 20%, shrunk by 10%, or
shifted by 10% of the box size. The shared-split columns use the three
shared-split checkpoints. The last column compares their reported study on
the image-level split with our rerun, which uses our reproduction of their
checkpoint because theirs was not distributed.

{md(bbox)}

## 7. Reproductions of team members' original experiments

| Component | Metric | Reported | Re-run here |
|---|---|---|---|
| Age ResNet18, GT crop (image-level split, seed 42) | test macro-F1 | 0.828 | 0.825 |
| Age ResNet18, full image (same split) | test macro-F1 | 0.824 | 0.794 |
| Antler ResNet18, GT crop (image-level split, seed 42) | test macro-F1 | 0.822 | {ao['gt_crop']:.3f} |
| Antler ResNet18, full image (same split) | test macro-F1 | 0.737 | {ao['full']:.3f} |
| Haar + SVM final protocol (their camera split) | test TP / FP / FN, F1 | 32 / 257 / 243, 0.113 | 32 / 257 / 243, 0.113 |

The image-level split lets photos from the same camera appear in train and
test; on the camera-grouped split the full-image age model drops to
{resnet_age('full')[1]} macro-F1 (3 seeds) and cropping becomes a clear gain.
The antler rerun uses their split code and seed and gets the same 732 test
images. The small differences come from non-deterministic GPU training.

## 8. Key findings

1. Deep models are far better than classical ones at classifying the deer:
   {pm(ft[ft.backbone=='eva02_b448'].test_comp_f1)} Kaggle F1 for the best ViT against
   {cls.loc[('crop','sift+canny')].test_comp_f1:.3f} for SIFT + Canny. The deep detector is also far better than
   the classical one (AP@0.5 {yd['map50']:.3f} against {hf.ap50:.3f}) at a similar CPU cost
   (25 ms on 8 threads against 223 ms on one core), and takes 3 ms on a GPU.
2. Cropping to the deer helps every method on the shared split: classical,
   both ResNet18 baselines, YOLO-cls and ViT.
3. A good detector loses almost nothing. The DINOv2 probe scores {p_crop.test_comp_f1:.3f} on
   GT crops and {det.loc[('yolo','vit_probe_dinov2_b448')].comp_f1:.3f} on YOLO-detected crops; the classical classifier scores
   {det.loc[('gt','classical_sift+canny')].comp_f1:.3f} and {det.loc[('yolo','classical_sift+canny')].comp_f1:.3f}. The pipeline therefore works without the provided boxes.
4. Bad boxes hurt, but small box errors do not. Haar boxes (mean IoU 0.24)
   lower every classifier's F1 (ViT probe {det.loc[('haar_tuned','vit_probe_dinov2_b448')].comp_f1:.3f}, classical
   {det.loc[('haar_tuned','classical_sift+canny')].comp_f1:.3f}). Padding, shrinking or shifting a correct box by 10-20%
   (IoU 0.59-0.86) changes the age ResNet18's macro F1 by 0.01 or less on the
   shared split, which is within seed variation, though padding lowers young
   recall from 0.63 to 0.58 at 20%. The drop reported on the image-level split
   at 20% padding (-0.067) was -0.026 in our rerun.
5. Recall on the minority classes is the main weakness. The best models find
   65-68% of fawns and 75-80% of antlered deer at a precision near 0.9
   (section 2). Unless the thresholds are adjusted, this biases fawn-to-doe
   ratios downward.
6. Night infrared photos and small deer are the hardest cases for the deep
   models, at 0.12-0.14 lower Kaggle F1 for the ViT probe. The classical and
   Haar pipelines are weak everywhere and do not show this pattern (section 5).
7. Speed and accuracy. The automatic pipeline of YOLO11s and the DINOv2 probe
   scores {det.loc[('yolo','vit_probe_dinov2_b448')].comp_f1:.3f} at 38 ms per photo on GPU and 0.6 s on CPU. YOLO11s with
   YOLO11-cls scores {det.loc[('yolo','yolo_cls_ensemble')].comp_f1:.3f} at 74 ms per photo on CPU, which makes it the
   better choice without a GPU. The 3-seed YOLO-cls ensembles cost three times
   as much as a single model pair and score no better on test (0.775 against
   0.777). Fine-tuning a ViT adds about 0.01 F1 over the frozen probe at the
   same inference cost.
"""
    (ROOT / "RESULTS.md").write_text(text)
    t1.to_csv(R / "summary_methods.csv", index=False)
    t2.to_csv(R / "summary_detectors.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
