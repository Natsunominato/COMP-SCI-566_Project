# Deer Population Dynamics with Computer Vision
A project for CS 566: Computer Vision, Fall 2026 (UW-Madison)

This project classifies deer in trail-camera photos for the Snapshot Wisconsin: Oh Deer challenge
([Kaggle](https://www.kaggle.com/competitions/snapshot-wi-oh-deer/overview), part of the UW-Madison
2026 Machine Learning Marathon). For each photo we predict the deer's age (adult or young) and
antler status (antlered or antlerless). Together these give the three competition classes:

| Class | Meaning |
|---|---|
| `ADULT_ANTLERED` | buck |
| `ADULT_ANTLERLESS` | doe (or antlerless buck) |
| `YOUNG_ANTLERLESS` | fawn |

Snapshot Wisconsin uses fawn-to-doe ratios from summer photos as an input to Wisconsin's deer
population model. Labelling these photos automatically could reduce the manual review needed to
get those counts.

The pipeline has two stages. First a detector finds the deer in the frame (or we use the box
provided with the dataset). Then a classifier labels the deer region as adult or young and
antlered or antlerless.

Our research question is how much localization matters for this task. We compare the same
classifiers on three inputs: the full frame, a crop from the provided (ground-truth, GT) box, and
a crop from an automatically detected box. We also compare classical methods (Canny, SIFT, Haar
features, SVMs) with deep models (CNNs and vision transformers).

All results and analysis are in [RESULTS.md](RESULTS.md). The project webpage is in
[web/](web/cs566.html).

## Headline results

All numbers are on a 748-image held-out test split, grouped by camera so that no camera appears
in both training and test. The score is the competition metric, macro F1 over the three classes.

| Method | Full frame | GT crop | Detected crop |
|---|---|---|---|
| Dense SIFT + Canny features, linear SVM (classical) | 0.441 | 0.480 | 0.499 (YOLO), 0.390 (tuned Haar) |
| ResNet18 age + antler models, team baselines (CNN, 3 seeds) | 0.606 ± 0.009 | 0.729 ± 0.012 | - |
| YOLO11n-cls, one age and one antler model (CNN) | 0.630 | 0.746 | - |
| YOLO11-cls, tuned 3-seed ensembles (CNN) | - | 0.775 | 0.771 (YOLO) |
| DINOv2-B/448, frozen with a logistic head (ViT) | 0.781 | 0.814 | 0.813 (YOLO), 0.556 (tuned Haar) |
| DINOv2-B/448, fine-tuned (ViT, 3 seeds) | - | 0.825 ± 0.009 | - |
| EVA-02-B/448, fine-tuned (ViT, 3 seeds) | - | 0.826 ± 0.008 | - |

The team's ResNet18 baselines are two single-task models (age and antlers). Their predictions are
paired to give the 3-class score above. On each task, GT crops beat full frames: age macro F1
0.798 vs 0.742, antler macro F1 0.812 vs 0.692.

| Deer detector (test, IoU ≥ 0.5, both scored with the Haar pipeline's metric code) | AP@0.5 | Precision | Recall |
|---|---|---|---|
| Haar features + linear SVM (classical, tuned) | 0.063 | 0.268 | 0.029 |
| YOLO11s, single class (deep) | 0.998 | 0.982 | 0.996 |

| Automatic pipeline, starting from the original JPEG | Kaggle F1 | GPU ms/photo | CPU ms/photo |
|---|---|---|---|
| YOLO11s detector, then DINOv2-B/448 probe | 0.813 | 38 | 588 |
| YOLO11s detector, then YOLO11-cls classifiers | 0.771 | 33 | 74 |

Timings were measured on an RTX 4060 Ti and a Ryzen 7 9700X. RESULTS.md also has accuracy,
precision and recall for every method, and model sizes, throughput and memory use.

Main findings:
- Deep models beat the classical pipeline by a wide margin (0.83 vs 0.48).
- Cropping to the deer helps every classifier we tried.
- With a good detector, a detected crop works as well as a GT crop, so the pipeline does not need
  the provided boxes.
- With poor boxes (Haar), accuracy falls sharply. Small errors in a correct box (10-20% padding,
  shrinking or shifting) barely change the result.
- Every model misses fawns and antlered deer more often than it mislabels them. Fawn recall is
  0.65-0.68 at a precision of about 0.9, so automatic counts would undercount fawns.
- Night-time infrared frames and small, distant deer are the hardest cases.

## Team and components

| Component | Author | Location |
|---|---|---|
| Deep-learning age/antler classifiers (YOLO11-cls, ViT), YOLO11s deer detector, detected-crop pipeline, shared split, official test set predictions | Jonathan Gregory | [deep_learning/](deep_learning/README.md) |
| Classical classification baseline (dense SIFT + Canny + linear SVM) | Jonathan Gregory | [baselines/classical_classification/](baselines/classical_classification/README.md) |
| Age classification baseline (ResNet18, full frame vs crop) and bounding-box robustness | Jiatong Yan | [baselines/age_classification/](baselines/age_classification/README.md) |
| Classical deer detection baseline (Haar + linear SVM) | Yutong Yang | [baselines/deer_detection/](baselines/deer_detection/README.md), [final results](baselines/deer_detection/results/final/README.md) |
| Antler classification baseline (ResNet18, full frame vs GT crop) | Jacky Chen | [baselines/antler_classification/](baselines/antler_classification/README.md) |
| Project webpage and proposal | Jacky Chen | [web/](web/cs566.html) |

## Data and evaluation

The dataset has 4,880 labelled deer photos, each with one normalized bounding box and age and
antler labels. The boxes match MegaDetector output (confidence at least 0.95). One JPEG is
truncated and is loaded with PIL's truncated-image mode. The official Kaggle test set
(`Snapshot_WI-Oh_Deer_Photos_Test`) has no labels, so we can only make predictions for it.

All components use one shared split ([splits/team_split.csv](splits/team_split.csv)): 70/15/15,
grouped by camera location, giving 3,360 train, 772 val and 748 test images. Consecutive frames
from one camera are nearly identical, so an image-level split would put near-copies of test images
in the training set. Of 500 candidate seeds, we kept the one that best preserves class balance.
Hyper-parameters, epochs and probe regularization are chosen on val, and test is scored once.

`deep_learning/deer_classifier.py build` makes three versions of each image:
- `raw`: the original 4:3 frame. Ultralytics center-crops it to a square, which cuts off the edges.
- `full`: the whole frame, padded (letterboxed) to a square.
- `crop`: the GT box plus a 10% margin, padded to a square.

Detected crops are made the same way from the detector's highest-confidence box.

Every classifier, including the team baselines, is scored by the same code from its per-image
test predictions (`tools/analysis_breakdown.py metrics`): the competition macro F1, macro F1 for
each task, and accuracy, precision and recall. Both detectors are scored by the Haar pipeline's metric code: AP@0.5, precision, recall and IoU.

Each classmate's baseline was run on the shared split, and also rerun in its original protocol to
check the reported numbers (RESULTS.md, section 7). For example, the antler baseline reproduced
at 0.823 against 0.822 reported. The original image-level split had inflated the full-frame
models: the age model scores 0.824 there but 0.742 on the camera-grouped split.

## Repository layout

```
deep_learning/          deep-learning pipelines (README inside)
  deer_classifier.py      shared data prep (EDA, split, image variants), YOLO11-cls training,
                          sweeps and ensembles, official test set predictions
  vit_compare.py          ViT backbones (DINOv2, DINOv3, EVA-02, BioCLIP 2): probes, fine-tunes
  detected_crops.py       YOLO11s deer detector; classifies detected crops (YOLO, Haar or GT boxes)
  detr_compare.py         RT-DETR vs YOLO detection-as-classification (set up but not run)
  CS_566_Project.ipynb    original Colab notebook that deer_classifier.py was ported from
baselines/              team baselines, one folder each (README inside)
  deer_detection/           Haar + linear SVM deer detector (python -m ohdeer)
  age_classification/       age ResNet18 and the bounding-box perturbation study
  antler_classification/    antler ResNet18, with runs/ holding its original results
  classical_classification/ dense SIFT + Canny + linear SVM classifier
tools/                  scripts that span components
  export_team_split.py        writes splits/ in each component's format
  tune_haar.py                tunes the Haar detector inside its own pipeline (selected on val)
  haar_hardneg_experiment.py  separate experiment: Haar with hard-negative mining
  run_antler_shared.py        reruns the antler ResNet18 baseline (original protocol and shared split)
  run_age_bbox_shared.py      reruns the age bounding-box study (shared split and original)
  analysis_breakdown.py       error breakdown (day/night, deer size) and precision/recall tables
  benchmark_speed.py          speed, size and memory of every model and of the full pipelines
  yolo_detector_shared_metrics.py  scores the YOLO detector with the Haar pipeline's metric code
  resnet18_pair_predictions.py     pairs the age and antler ResNet18s into 3-class predictions
  build_results.py            collects output/ into results/*.csv and RESULTS.md
splits/                 shared camera-grouped split
results/                summary CSVs behind RESULTS.md
web/                    project webpage
```

`output/` (runs, models, predictions) and `snapshot-wi-oh-deer/` (data) are not tracked by git.

## Running locally

Download the Kaggle data into `snapshot-wi-oh-deer/` at the repository root. The scripts need a
CUDA GPU; we used an 8 GB RTX 4060 Ti. On machines with about 16 GB of RAM, use 4 or fewer
data-loader workers.

```bash
conda env create -f environment.yml
conda activate cs566

# 1. Data: plots, camera-grouped split, image variants, team split files
python deep_learning/deer_classifier.py eda split build
python tools/export_team_split.py

# 2. CNN classifiers (YOLO11-cls)
python deep_learning/deer_classifier.py compare          # raw vs full vs crop, same settings
python deep_learning/deer_classifier.py sweep --variant crop
python deep_learning/deer_classifier.py final            # tuned 3-seed ensembles on val/test

# 3. ViT classifiers
python deep_learning/vit_compare.py probe3                    # frozen backbones, 3-class head
python deep_learning/vit_compare.py probe3 --images full      # same, on full frames
python deep_learning/vit_compare.py finetune --backbone dinov2_b448 --task comp --seed 0
python deep_learning/vit_compare.py export-ft                 # test predictions of the fine-tunes

# 4. Classical classifier (one BLAS thread; the script runs its own worker processes)
OMP_NUM_THREADS=1 python baselines/classical_classification/classical_compare.py

# 5. Detectors and detected crops
python deep_learning/detected_crops.py train-yolo
python tools/tune_haar.py tune && python tools/tune_haar.py final --config "neg128+side640+c0.1"
python deep_learning/detected_crops.py evaluate --detector yolo     # also: haar, haar_tuned, gt
python deep_learning/detected_crops.py report

# 6. Classmates' baselines on the shared split
python tools/run_antler_shared.py
python tools/run_age_bbox_shared.py
python tools/resnet18_pair_predictions.py

# 7. Error analysis, metrics, speed, and the results summary
python tools/analysis_breakdown.py export-vit && python tools/analysis_breakdown.py export-vit --images full
python tools/analysis_breakdown.py report
python tools/analysis_breakdown.py metrics
python tools/yolo_detector_shared_metrics.py
python tools/benchmark_speed.py              # run on an idle machine
python tools/build_results.py
```

Each component can also be run on its own; see the README in its folder.

## Predictions for the official test set

```bash
python deep_learning/deer_classifier.py predict                            # output/submission_crop.csv (YOLO ensembles)
python deep_learning/vit_compare.py submit --spec dinov2_b448+eva02_b448   # output/submission_vit_dinov2_b448-eva02_b448.csv
```

Both use the provided boxes on the official test photos and write one row per image with the
predicted class, in the competition's submission format.

## References

1. Snapshot Wisconsin: Oh Deer, Kaggle. https://www.kaggle.com/competitions/snapshot-wi-oh-deer
2. G. Jocher and J. Qiu, Ultralytics YOLO11, 2024.
3. M. Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision," TMLR 2024.
4. Y. Fang et al., "EVA-02: A Visual Representation for Neon Genesis," 2023.
5. D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints," IJCV 2004.
6. J. Canny, "A Computational Approach to Edge Detection," IEEE TPAMI 1986.
7. P. Viola and M. Jones, "Rapid Object Detection using a Boosted Cascade of Simple Features," CVPR 2001.
8. S. Beery, D. Morris and S. Yang, "Efficient Pipeline for Camera Trap Image Review" (MegaDetector), 2019.
