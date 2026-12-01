# Classical deer detection baseline

This directory contains the final component experiment and the archived midterm pilot.
See results/final and docs/METHOD.md for the latest measured results.

This CS 566 baseline uses integral images, random Haar features, a linear SVM,
multiscale sliding windows, and non-maximum suppression. It localizes deer;
age and antler classifiers are separate team components.

Run every command below from `baselines/deer_detection` after cloning the team
repository and checking out `baseline-deer-detection`.

## Setup and software checks

Python 3.10 or newer is required. Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m ohdeer demo --output outputs/demo
```

On Linux/macOS, use `.venv/bin/python` instead. The demo uses synthetic shapes
and verifies software execution; its metrics are not real deer results.

## Real Snapshot Wisconsin experiment

Download the competition data after accepting its rules:
https://www.kaggle.com/competitions/snapshot-wi-oh-deer

Extract the original archive into `data/raw`. Expected contents include
`Snapshot_WI-Oh_Deer_data-v2.csv`, `Snapshot_WI-Oh_Deer_locs-v2.csv`, and
`Snapshot_WI-Oh_Deer_Photos/Deer/*.jpg`. Do not commit the dataset.

```powershell
.\.venv\Scripts\python.exe -m ohdeer prepare-kaggle --root data/raw --output data/manifest.json
.\.venv\Scripts\python.exe -m ohdeer run --manifest data/manifest.json --image-root data/raw/Snapshot_WI-Oh_Deer_Photos/Deer --config configs/kaggle_corrected.json --output outputs/kaggle_corrected
.\.venv\Scripts\python.exe tools/analyze_errors.py --manifest data/manifest.json --image-root data/raw/Snapshot_WI-Oh_Deer_Photos/Deer --results outputs/kaggle_corrected
```

The adapter checks image hashes and keeps camera groups apart. The default
split is provisional: use `prepare-kaggle --shared-split TEAM_SPLIT.csv` with a
team-agreed `image_id,split` CSV for cross-method comparisons. See
[annotation details](docs/ANNOTATIONS.md) for constraints.

The corrected pilot uses 200 training and 100 validation images, 256 Haar
features, 64 sampled background windows per training image, scan-aligned
positive examples, and an unweighted linear SVM. It is CPU-only.

## Archived midterm pilot results and limitations

On the seeded, camera-separated 100-image validation subset: TP=12, FP=150,
FN=88, precision=7.41%, recall=12%, F1=0.09160, AP at IoU 0.5=0.02956.
A repeat local run averaged 0.628 seconds/image; timing varies by hardware.
This is a weak baseline, not a reliable detector. Full comparison and failure
analysis are in [ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md).

There is one supplied box per image; additional unannotated deer were observed.
Background sampling is explicitly a weak-label assumption, and hard-negative
mining is disabled. Metrics measure supplied-box agreement, not complete deer
accuracy. Scores are SVM margins, not probabilities. No empty-frame false-alarm
evaluation or independent final test has been completed.

## Outputs and integration

Each real run saves model.joblib, training.json, predictions.csv, inference.json,
metrics.json, report.md, precision_recall.png, and example_00.jpg through
example_11.jpg. The analysis command adds error_analysis.json and
errors_by_image.csv. Green boxes show references; red boxes show predictions
at the operating threshold. predictions.csv also retains lower-score proposals
for the PR curve. Raw outputs, models, virtual environments, and data are ignored.

For downstream classifiers, prediction CSV columns are image_id, xmin, ymin,
xmax, ymax, score. Coordinates are original-image pixel xyxy, half-open. Filter
by the model configuration's score_threshold before cropping; handle multiple
or missing detections. SVM scores are not directly comparable to neural model
confidence scores. Evaluate all methods with the same approved split and IoU.

## Standalone Colab

Upload `notebooks/OhDeer_Baseline_Colab.ipynb` to Colab. It embeds the same source
package; no GitHub clone is required. Default demo mode is a software check.
For real data, set MODE to "real", point DATA_ROOT to extracted data, or set
ZIP_PATH to the dataset archive (mount Drive first if stored there). Run all
cells. A fresh local kernel executed all nine real-mode code cells and matched
CLI metrics; an actual Google-hosted session has not been verified.

Run `python tools/build_colab.py` after editing packaged source to regenerate
the notebook and SOURCE_SHA256.json. CI runs unit tests and a synthetic demo;
it does not download the competition dataset or prove detector quality.

## References

- CS 566 Lecture 11: Haar features, integral images, linear SVM, sliding windows.
- https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html


## Final component experiment

The final protocol uses all decodable original training images. Development
images are from original validation cameras already represented in the recorded
midterm evaluations. Final test cameras are the remaining original validation
cameras. Camera IDs and exact image hashes must be disjoint. This design avoids
relabeling already inspected validation images as a new independent test.
The packaged history file contains image IDs and run hashes, not photographs.

```powershell
.\.venv\Scripts\python.exe -m ohdeer.final_protocol --manifest data/manifest.json --image-root data/raw/Snapshot_WI-Oh_Deer_Photos/Deer --history configs/midterm_evaluation_history.json --config configs/kaggle_final.json --output outputs/final
```

The command strictly decodes images and records exclusions, freezes partition
manifests and assignments, trains once, selects the maximum-F1 operating threshold
on development predictions only, then evaluates the final test once. It reports
both score-zero and development-selected operating points plus AP@0.5. A rerun
will not silently retrain or recalibrate an existing experiment. After interruption,
use the same command with `--stage development` if training finished, or
`--stage test` if threshold.json exists. Never change settings in response to
final test scores and continue calling that test independent.

`outputs/final/final_summary.json` is the main result. The test folder includes
raw proposals, figures, final_metrics.json and target_boxes.csv. The calibrated
model is outputs/final/model_calibrated.joblib. The split is component-specific;
it is not the age classifier's 732-image test split or a team-approved benchmark.

### Predict new images without labels

```powershell
.\.venv\Scripts\python.exe -m ohdeer.infer --model outputs/final/model_calibrated.joblib --images PATH_TO_IMAGES --output outputs/new_predictions
```

This accepts a file or a folder and writes detections.csv, target_boxes.csv,
inference_summary.json and up to 12 visual examples. No annotations are required.
The target CSV uses filename,x1,y1,x2,y2,score and the highest-scoring available
box per image, without selecting by ground-truth overlap. Missing boxes are
omitted and availability is reported. Availability is not detection recall, and
multiple deer make the labeled target ambiguous. The age team's current adapter
accepts the required first five columns and ignores score. Classification weights
and a genuinely shared held-out split are still required for an end-to-end test.

Real-mode Colab now defaults to EXPERIMENT="final"; use EXPERIMENT="pilot" for
the historical small experiment. MODE="demo" still performs only a synthetic
software check. The final protocol is CPU-only and takes longer than the pilot.


### Parallel processing and latency

Set `OHDEER_INFERENCE_WORKERS` to 2 through 8 for concurrent image inference;
the default is one worker. Keep OMP_NUM_THREADS and OPENBLAS_NUM_THREADS at 1
when using several workers. Predictions preserve input order. Parallel worker
times measure contended latency and differ from serial latency. After final
evaluation, tools/benchmark_latency.py measures serial processing separately.
Notebook embedded-source hashes use canonical UTF-8 LF file content, so Windows
and Linux checkouts share the same packaged source hashes.


## Final measured results

On the reserved 275-image camera-group test, AP@0.5 is 0.042675. At the
threshold selected on development data (-0.041695), precision is 9.57%, recall
is 13.82% and F1 is 0.113095. At threshold zero, precision is 11.07%, recall
11.64% and F1 0.113475. The development-selected threshold raised test recall
without improving test F1; it was not replaced after viewing the test.

A serial benchmark on the first 20 test frames averaged 0.746 seconds/image.
Original and revised midterm models, frozen beforehand, obtained AP@0.5 of
0.001093 and 0.028638 on this same test. These comparisons do not isolate every
training choice. The final model remains weak, particularly for small deer.

The exported target CSV has boxes for 135/275 test images, with only 28/275
selected boxes matching supplied references at IoU >= 0.5. Its schema was
accepted by the age team's parser; classifier inference and joint evaluation
were not completed. See results/final/metrics.json for exact results and
limitations, and docs/METHOD.md for technical details.
