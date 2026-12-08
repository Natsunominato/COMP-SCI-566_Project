# Deer Population Dynamics with Computer Vision
A project for CS 566: Computer Vision, Fall 2026 (UW-Madison)

This project classifies deer in trail-camera photos for the **Snapshot Wisconsin: Oh Deer** challenge
([Kaggle](https://www.kaggle.com/competitions/snapshot-wi-oh-deer/overview), part of the UW-Madison
2026 Machine Learning Marathon). For each photo we predict the deer's **age** (adult / young) and
**antler status** (antlered / antlerless). Together these give the three competition classes:

| Class | Meaning |
|---|---|
| `ADULT_ANTLERED` | buck |
| `ADULT_ANTLERLESS` | doe (or antlerless buck) |
| `YOUNG_ANTLERLESS` | fawn |

Snapshot Wisconsin uses fawn-to-doe ratios from summer photos as an input to Wisconsin's deer
population model. Labelling these photos automatically could cut down the manual review needed
to get those counts.

The pipeline has two stages:

1. **Localize** the deer in the frame (a detector, or the dataset's provided box).
2. **Classify** the deer region as adult/young and antlered/antlerless.

The research question is **how much localization matters** for this fine-grained task. We compare
the same classifiers on three inputs: the **full frame**, a **ground-truth (GT) crop**, and an
**automatically detected crop**. We also compare **classical** methods (Canny, SIFT, Haar
features, SVMs) with **deep** models (CNNs and vision transformers).

**Full results and analysis: [RESULTS.md](RESULTS.md).** The project webpage is in [web/](web/cs566.html).

## Headline results

All numbers below are on a 748-image held-out test split. The split is grouped by camera, so no
camera appears in both training and test. The score is the competition metric: macro F1 over the
three classes.

| Method | Full frame | GT crop | Detected crop |
|---|---|---|---|
| Dense SIFT + Canny features, linear SVM (classical) | 0.441 | 0.480 | 0.499 (YOLO) / 0.390 (tuned Haar) |
| YOLO11-cls, tuned 3-seed ensembles (CNN) | 0.630 | 0.775 | 0.771 (YOLO detector) |
| DINOv2-B/448, frozen + logistic head (ViT) | 0.781 | 0.814 | 0.813 (YOLO) / 0.556 (tuned Haar) |
| DINOv2-B/448, full fine-tune (ViT, 3 seeds) | – | 0.825 ± 0.009 | – |
| EVA-02-B/448, full fine-tune (ViT, 3 seeds) | – | 0.826 ± 0.008 | – |

The team's single-task ResNet18 baselines tell the same story on the shared split: GT crops
beat full frames for age (macro F1 0.798 vs 0.742) and antlers (0.812 vs 0.692).

| Deer detector (test, IoU ≥ 0.5) | AP@0.5 | Precision | Recall |
|---|---|---|---|
| Haar features + linear SVM (classical, tuned) | 0.063 | 0.268 | 0.029 |
| YOLO11s, single class (deep) | 0.989 | 0.992 | 0.996 |

| Fully automatic pipeline (from the original JPEG) | Kaggle F1 | GPU ms/photo | CPU ms/photo |
|---|---|---|---|
| YOLO11s detector → DINOv2-B/448 probe | 0.813 | 38 | 588 |
| YOLO11s detector → YOLO11-cls classifiers | 0.771 | 33 | 74 |

Timings are from an RTX 4060 Ti and a Ryzen 7 9700X. RESULTS.md also has accuracy, precision and
recall for every method, plus model sizes, throughput and memory use.

Main findings:
- Deep models beat the classical pipeline by a wide margin (0.83 vs 0.48).
- Cropping to the deer helps every classifier we tried.
- With a good detector, a detected crop is as good as a GT crop, so the pipeline runs end to end
  without the provided boxes.
- With poor boxes (Haar), accuracy falls sharply. Small errors in a correct box (10–20% padding,
  shrinking or shifting) barely change the result.
- Every model misses fawns and antlered deer more often than it mislabels them (fawn recall about
  0.65–0.68 at precision about 0.9), so automatic counts undercount fawns.
- Night-time infrared frames and small, distant deer are the hardest cases.

## Team and components

| Component | Author | Location |
|---|---|---|
| Deep-learning age/antler classifiers (YOLO11-cls, ViT), YOLO11s deer detector, detected-crop pipeline, shared split, Kaggle submission | Jonathan Gregory | [deep_learning/](deep_learning/README.md) |
| Classical classification baseline (dense SIFT + Canny + linear SVM) | Jonathan Gregory | [baselines/classical_classification/](baselines/classical_classification/README.md) |
| Age classification baseline (ResNet18, full frame vs crop) and bounding-box robustness | Jiatong Yan | [baselines/age_classification/](baselines/age_classification/README.md) |
| Classical deer detection baseline (Haar + linear SVM) | Yutong Yang | [baselines/deer_detection/](baselines/deer_detection/README.md), [final results](baselines/deer_detection/results/final/README.md) |
| Antler classification baseline (ResNet18, full frame vs GT crop) | Jacky Chen | [baselines/antler_classification/](baselines/antler_classification/README.md) |
| Project webpage and proposal | Jacky Chen | [web/](web/cs566.html) |

## Data and evaluation protocol

- **Dataset:** 4,880 labelled deer photos, each with one normalized bounding box plus age and
  antler labels. The boxes match MegaDetector output (confidence ≥ 0.95). One JPEG is truncated
  and is loaded with PIL's truncated-image mode. The official Kaggle test set
  (`Snapshot_WI-Oh_Deer_Photos_Test`) is **unlabelled**, so it is used only to make submissions.
- **Shared split** ([splits/team_split.csv](splits/team_split.csv)): 70/15/15, grouped by camera
  location, giving 3,360 train / 772 val / 748 test images. Consecutive frames from one camera are
  nearly identical, so an image-level split leaks test images into training. The split seed is the
  one (of 500 tried) that best preserves class balance.
- **Model selection** (hyper-parameters, epochs, probe regularization) uses **val only**. Test is
  scored once.
- **Image variants**, built by `deep_learning/deer_classifier.py build`:
  - `raw`: the original 4:3 frame. Ultralytics center-crops it to a square, which cuts off the edges.
  - `full`: the whole frame letterboxed (padded) to a square.
  - `crop`: the GT box plus a 10% margin, letterboxed to a square.

  Detected crops are made exactly the same way, from the detector's highest-confidence box.
- **Metrics:** competition macro F1 (3 classes). We also report per-task balanced accuracy and
  macro F1. Detectors are scored with AP@0.5, precision, recall and IoU.
- **Same split for everyone:** every component, including all three classmates' baselines and
  the box-robustness study, is trained and tested on the shared split. Each classmate's
  experiment was also rerun in its original protocol to confirm the reported numbers (see
  RESULTS.md §7). For example, the antler baseline reproduced at 0.823 vs 0.822 reported. The
  image-level split had inflated the full-frame models: age went from 0.824 to 0.742 macro F1
  on the camera-grouped split.

## Repository layout

```
deep_learning/          Deep-learning pipelines (README inside)
  deer_classifier.py      shared data prep (EDA, split, image variants) + YOLO11-cls train/sweep/ensembles, Kaggle predict
  vit_compare.py          ViT backbones (DINOv2, DINOv3, EVA-02, BioCLIP 2): probes, fine-tunes, submit
  detected_crops.py       YOLO11s deer detector; classify detected crops (YOLO / Haar / GT boxes); F1 by IoU bin
  detr_compare.py         RT-DETR vs YOLO detection-as-classification (scaffolded; not run)
  CS_566_Project.ipynb    original Colab notebook that deer_classifier.py was ported from
baselines/              Team baselines, one self-contained folder each (README inside)
  deer_detection/           Haar + linear SVM deer detector (`python -m ohdeer`)
  age_classification/       age ResNet18 + bounding-box perturbation study
  antler_classification/    antler ResNet18 (+ runs/ with its original results)
  classical_classification/ dense SIFT + Canny + linear SVM classifier
tools/                  Cross-component scripts
  export_team_split.py        write splits/ in each component's format
  tune_haar.py                tune the Haar detector inside its own pipeline (val-selected)
  haar_hardneg_experiment.py  separate experiment: Haar with hard-negative mining (overrides a safety guard)
  run_antler_shared.py        rerun the antler ResNet18 baseline (original protocol + shared split)
  run_age_bbox_shared.py      rerun the age bounding-box robustness study (shared split + original)
  analysis_breakdown.py       error breakdown (day/night, deer size) and full accuracy/precision/recall tables
  benchmark_speed.py          speed/size/memory of every model and of the end-to-end pipelines
  build_results.py            collect output/ into results/*.csv and RESULTS.md
splits/                 shared camera-grouped split
results/                committed summary CSVs behind RESULTS.md
web/                    project webpage
```

`output/` (all runs, models, predictions) and `snapshot-wi-oh-deer/` (data) are gitignored.

## Running locally

Download the Kaggle data into `snapshot-wi-oh-deer/` at the repo root. The scripts need a
CUDA GPU; we used an 8 GB RTX 4060 Ti. On machines with about 16 GB of RAM, keep data-loader
workers at 4 or fewer.

```bash
conda env create -f environment.yml
conda activate cs566

# 1. Data: plots, camera-grouped split, image variants, team split files
python deep_learning/deer_classifier.py eda split build
python tools/export_team_split.py

# 2. CNN classifiers (YOLO11-cls)
python deep_learning/deer_classifier.py compare          # raw vs full vs crop, identical settings
python deep_learning/deer_classifier.py sweep --variant crop
python deep_learning/deer_classifier.py final            # tuned 3-seed ensembles on val/test

# 3. ViT classifiers
python deep_learning/vit_compare.py probe3                                  # frozen backbones, 3-class head
python deep_learning/vit_compare.py probe3 --images full                    # same, on full frames
python deep_learning/vit_compare.py finetune --backbone dinov2_b448 --task comp --seed 0
python deep_learning/vit_compare.py export-ft                               # per-image test predictions of fine-tunes

# 4. Classical classifier (set BLAS to one thread; the script parallelizes itself)
OMP_NUM_THREADS=1 python baselines/classical_classification/classical_compare.py

# 5. Detectors and the detected-crop condition
python deep_learning/detected_crops.py train-yolo
python tools/tune_haar.py tune && python tools/tune_haar.py final --config "neg128+side640+c0.1"
python deep_learning/detected_crops.py evaluate --detector yolo     # also: haar, haar_tuned, gt
python deep_learning/detected_crops.py report

# 6. Classmates' baselines on the shared split (ResNet18 age/antler, box robustness)
python tools/run_antler_shared.py
python tools/run_age_bbox_shared.py

# 7. Error analysis, full metrics, speed, and the results summary
python tools/analysis_breakdown.py export-vit && python tools/analysis_breakdown.py report
python tools/analysis_breakdown.py metrics
python tools/benchmark_speed.py              # run on an idle machine
python tools/build_results.py
```

Each component also runs standalone; see the README in its folder.

## Kaggle submission

```bash
python deep_learning/deer_classifier.py predict                               # -> output/submission_crop.csv (YOLO ensembles)
python deep_learning/vit_compare.py submit --spec dinov2_b448+eva02_b448      # -> output/submission_vit_dinov2_b448-eva02_b448.csv
```

Both use the provided boxes on the official test photos. Each submission has one row per image
and a predicted class (`ADULT_ANTLERED` / `ADULT_ANTLERLESS` / `YOUNG_ANTLERLESS`).

## References

1. Snapshot Wisconsin: Oh Deer, Kaggle. https://www.kaggle.com/competitions/snapshot-wi-oh-deer
2. G. Jocher and J. Qiu, *Ultralytics YOLO11*, 2024.
3. M. Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision," TMLR 2024.
4. Y. Fang et al., "EVA-02: A Visual Representation for Neon Genesis," 2023.
5. D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints," IJCV 2004.
6. J. Canny, "A Computational Approach to Edge Detection," IEEE TPAMI 1986.
7. P. Viola and M. Jones, "Rapid Object Detection using a Boosted Cascade of Simple Features," CVPR 2001.
8. S. Beery, D. Morris and S. Yang, "Efficient Pipeline for Camera Trap Image Review" (MegaDetector), 2019.
