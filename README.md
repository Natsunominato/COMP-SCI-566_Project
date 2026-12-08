# COMP-SCI-566_Project
A project for CS 566: Computer Vision, Fall 2026

Deer age and antler classification from trail-camera images for the Snapshot Wisconsin: Oh Deer challenge.

## Components

| Component | Author | Location |
|---|---|---|
| Age/antler classifiers (YOLO11-cls, ViT), Kaggle submission | Jonathan Gregory | [deer_classifier.py](deer_classifier.py), [vit_compare.py](vit_compare.py) |
| Age classification baseline (ResNet18, full frame vs crop) | Jiatong Yan | [age_classification/](age_classification/OhDeer_Age_GitHub_Ready/README.md) |
| Classical deer detection baseline (Haar + linear SVM) | Yutong Yang | [baselines/deer_detection/](baselines/deer_detection/README.md), [final results](baselines/deer_detection/results/final/README.md) |
| Antler classification baseline (ResNet18, full frame vs GT crop) | Jacky Chen | [baseline-antler-detection/](baseline-antler-detection/README.md), results in [runs/](runs/results_table.csv) |
| Project webpage and proposal | Jacky Chen | [web/](web/cs566.html) |

## Running locally

Place the Kaggle data in `snapshot-wi-oh-deer/` at the repo root, then:

```bash
conda env create -f environment.yml
conda activate cs566
python deer_classifier.py eda split build   # plots, camera-grouped split, image variants
python deer_classifier.py compare           # raw vs letterboxed vs bbox-cropped images
python deer_classifier.py sweep --variant crop --task antler --configs s320_adamw_e100
python deer_classifier.py final predict     # score seed ensembles, write submission
```

Everything is written to `output/` (results tables in `output/experiments/`,
training runs in `output/runs/`, Kaggle submission in `output/submission_crop.csv`).
The official test set (`Snapshot_WI-Oh_Deer_Photos_Test`) is unlabelled, so it is
only predicted; models are scored on the held-out camera-grouped test split.
