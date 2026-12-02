# COMP-SCI-566_Project
A project for CS 566: Computer Vision, Fall 2026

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
