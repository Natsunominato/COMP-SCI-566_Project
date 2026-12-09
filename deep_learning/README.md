# Deep learning: age and antler classification

Deep-learning pipelines for the Snapshot Wisconsin: Oh Deer challenge (CS 566, Fall 2026).
Given a trail-camera photo, the models predict the deer's competition class (`ADULT_ANTLERED`,
`ADULT_ANTLERLESS` or `YOUNG_ANTLERLESS`), which combines age (adult / young) and antler status
(antlered / antlerless). They run either on a box the dataset provides or on one found by our own
detector.

Author: Jonathan Gregory. The team's other components live in [../baselines/](../baselines/).

## Overview

Two families of classifiers, compared on the same inputs:

1. CNNs: YOLO11-cls ([Ultralytics](https://github.com/ultralytics/ultralytics)). Separate
   age and antler models are fine-tuned. The final models are 3-seed ensembles: YOLO11m at
   224 px for age and YOLO11s at 320 px for antlers.
2. Vision transformers. These include DINOv2, DINOv3, EVA-02 and BioCLIP 2. We either
   (a) freeze the backbone and fit a logistic-regression "probe" on its features, or
   (b) fine-tune the whole network on the 3-class label.

Each classifier is tested on three inputs: the full frame, a ground-truth (GT) crop and a
detected crop. The detected crop comes from a YOLO11s single-class deer detector trained here,
or from the classical Haar detector in [../baselines/deer_detection/](../baselines/deer_detection/).

## Files

| File | Purpose |
|---|---|
| `deer_classifier.py` | Shared data prep (EDA, camera-grouped split, image variants), then YOLO11-cls training, sweeps, seed ensembles and official test set predictions |
| `vit_compare.py` | ViT backbones: frozen probes (per task and 3-class), full fine-tuning, test-prediction export, official test set predictions |
| `detected_crops.py` | Trains the YOLO11s deer detector; crops each test photo to its top box (YOLO, Haar or GT) and classifies the crop with the ViT probe, the YOLO-cls ensembles and the classical SVM; F1 by IoU bin |
| `detr_compare.py` | RT-DETR vs YOLO detection-as-classification (scaffolded; not run for the reported results) |
| `CS_566_Project.ipynb` | The original Colab notebook that `deer_classifier.py` was ported from |

## Data and split

Download the Kaggle data into `snapshot-wi-oh-deer/` at the repository root. The data is not
included in the repo.

```bash
python deep_learning/deer_classifier.py eda split build
python tools/export_team_split.py      # writes the same split in every component's format to splits/
```

- `split` makes the team's camera-grouped 70/15/15 split: 3,360 train / 772 val / 748 test. No
  camera appears in more than one split, and the seed is the one that best preserves class balance.
- `build` writes three image variants to `output/images/`:
  - `raw`: the original 4:3 frame.
  - `full`: the whole frame letterboxed (padded) to a square.
  - `crop`: the GT box plus a 10% margin, letterboxed.

Every component in the repo, including the baselines, uses this split. All outputs go to
`output/`, which is gitignored.

## Usage

Run from the repository root with the `cs566` environment (`conda env create -f environment.yml`)
or with `pip install -r deep_learning/requirements.txt`. A CUDA GPU is expected; we used an 8 GB
RTX 4060 Ti. On machines with about 16 GB of RAM, keep data-loader workers at 4 or fewer.

```bash
# YOLO11-cls
python deep_learning/deer_classifier.py compare              # raw vs full vs crop, identical settings
python deep_learning/deer_classifier.py sweep --variant crop # hyper-parameter sweep (val-selected)
python deep_learning/deer_classifier.py final                # tuned 3-seed ensembles on val/test

# ViTs
python deep_learning/vit_compare.py probe3                   # frozen backbones + 3-class logistic head
python deep_learning/vit_compare.py probe3 --images full     # same on full frames
python deep_learning/vit_compare.py finetune --backbone dinov2_b448 --task comp --seed 0
python deep_learning/vit_compare.py export-ft                # per-image test predictions of fine-tunes

# Detected crops
python deep_learning/detected_crops.py train-yolo
python deep_learning/detected_crops.py evaluate --detector yolo   # also: haar, haar_tuned, gt
python deep_learning/detected_crops.py report

# Predictions for the official (unlabelled) test set, using the provided boxes
python deep_learning/deer_classifier.py predict
python deep_learning/vit_compare.py submit --spec dinov2_b448+eva02_b448
```

## Training details

- Model selection: every model and setting is chosen on val only; test is scored once.
- YOLO11-cls: hyper-parameters are swept on GT crops; the winners are AdamW for 100 epochs,
  age `m224` and antler `s320`. Training is deterministic with seed 0; ensembles add seeds 1 and 2.
  Each model predicts at the image size it was trained with, and the ensemble averages
  probabilities.
- ViT probe: backbone features are averaged with a horizontally flipped copy, then
  standardized and fed to a logistic regression. C and the class weighting are chosen on val.
- ViT fine-tune: 3-class head, AdamW (backbone lr 2e-5, head lr ×10, weight decay 0.05),
  1 warm-up epoch then a cosine schedule, mixed precision, gradient checkpointing, 12 epochs,
  3 seeds. The best epoch is chosen on val. Test-time augmentation averages the image and its
  horizontal flip.
- Detector: YOLO11s with a single "deer" class, trained on 640×480 images for 50 epochs.
  Each photo uses its highest-confidence box; with no box, the full frame is used.

## Results (748-image held-out test, Kaggle macro F1)

| Classifier | Full frame | GT crop | YOLO-detected crop |
|---|---|---|---|
| YOLO11n-cls, single models | 0.630 | 0.746 | - |
| YOLO11-cls, tuned 3-seed ensembles | - | 0.775 | 0.771 |
| DINOv2-B/448, frozen probe | 0.781 | 0.814 | 0.813 |
| DINOv2-B/448, fine-tuned (3 seeds) | - | 0.825 ± 0.009 | - |
| EVA-02-B/448, fine-tuned (3 seeds) | - | 0.826 ± 0.008 | - |

The YOLO11s detector reaches AP@0.5 0.998 on test, scored with the Haar pipeline's metric code
so the two detectors are comparable (Ultralytics' own mAP50 is 0.989). The fully automatic pipeline (YOLO11s
detector, then the DINOv2 probe) takes about 38 ms per photo on GPU, counting everything from
reading the JPEG to the prediction. The full comparison, including the classical and team
baselines, precision and recall, speed and error breakdowns, is in [../RESULTS.md](../RESULTS.md).
