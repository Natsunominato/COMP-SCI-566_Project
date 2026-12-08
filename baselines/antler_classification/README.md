# COMP-SCI-566_Project
A project for CS 566: Computer Vision, Fall 2026

This repo contains a baseline antler classifier for trail-camera images from the Snapshot Wisconsin: Oh Deer Kaggle challenge (UW-Madison Machine Learning Marathon 2026). Given an image of a deer, the model predicts antlered vs. antlerless.

## Overview

A pretrained ResNet18 is fine-tuned on two inputs:

1. **Full image:** the whole trail-camera frame.
2. **Cropped box:** the deer cropped using the ground-truth bounding box

## Files in the repository

| File | Purpose |
|---|---|
| `load_labels.py` | Reads the labels and camera-location CSVs; builds the binary `antler` target and box corners |
| `splits.py` | Stratified train/val/test splitting and split checks |
| `make_splits.py` | One-off script to create and save the splits |
| `dataset.py` | PyTorch `DeerDataset` and the ground-truth crop helper |
| `train.py` | Fine-tunes a pretrained ResNet for one input mode |
| `evaluate.py` | Trains both input modes, then builds the comparison table and confusion matrices |

## Dataset

About 4,880 labeled deer images with normalized bounding boxes and antler labels, from the Kaggle competition page. The data is not included in this repo. Download it and arrange it like:

```
data/
├── Snapshot_WI-Oh_Deer_data-v2.csv
├── Snapshot_WI-Oh_Deer_locs-v2.csv
└── images/            # or wherever you point --img-dir
```

Splits are a fixed, stratified image-level split (seed 42): **3,415 train / 732 val / 732 test**. One unreadable image was removed.

## Setup

```bash
pip install torch torchvision scikit-learn pandas numpy pillow matplotlib
```

A GPU is used automatically if available.

## Usage

Create the splits (`evaluate.py` does this automatically if they don't exist):

```bash
python make_splits.py --data-dir data --seed 42
```

Train a single model:

```bash
python train.py --data-dir data --img-dir data/images --mode gt_crop --target antler
python train.py --data-dir data --img-dir data/images --mode full    --target antler
```

Run the full-image vs. cropped-box comparison:

```bash
python evaluate.py --data-dir data --img-dir data/images
```

Quick smoke test: add `--epochs 1 --workers 0`.

Useful options: `--arch {resnet18,resnet50}`, `--epochs`, `--batch-size`, `--lr`, `--size`, `--reuse` (skip finished runs), `--resplit` (rebuild splits).

Outputs go to `runs/`: per-run `best.pt`, `results.json`, and `test_preds.csv`, plus `results_table.csv` and `confusion_matrices.png`.

## Training details

- Model: ImageNet-pretrained ResNet18 with a single-logit head
- Loss: `BCEWithLogitsLoss` with `pos_weight` set from the training class balance
- Optimizer: AdamW, lr 1e-4, weight decay 1e-4, cosine annealing
- 5 epochs, batch size 8, 224×224 inputs
- Augmentation: random horizontal flip and color jitter
- The best epoch and decision threshold are chosen by validation F1, and that threshold is then applied to the test set

## Results (test set)

| Input | Threshold | Accuracy | Macro F1 | Antlered F1 | Antlered Precision | Antlered Recall |
|---|---|---|---|---|---|---|
| Full image | 0.30 | 0.7514 | 0.7365 | 0.6738 | 0.5562 | 0.8545 |
| Cropped box | 0.65 | 0.8525 | 0.8222 | 0.7488 | 0.7667 | 0.7318 |

![Confusion matrices](runs/confusion_matrices.png)

Cropping to the deer improves accuracy from 0.75 to 0.85 and antlered F1 from 0.6738 to 0.7488. Precision rises by 0.2105 (0.5562 → 0.7667) while recall falls by 0.1227 (0.8545 → 0.7318). The full-image model's low precision was limiting its F1, so the precision gain outweighs the recall loss. Specifically, false positives drop from 150 to 49 antlerless deer called antlered, while missed antlered deer rise from 32 to 59. Note that the crops use ground-truth boxes, so these results are likely an upper bound for a crop-based pipeline.

## References

1. Snapshot Wisconsin: Oh Deer, Kaggle. https://www.kaggle.com/competitions/snapshot-wi-oh-deer/overview
