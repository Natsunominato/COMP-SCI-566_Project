# Classical age and antler classifier (SIFT + Canny)

This is the classical classification baseline from the project proposal. It uses hand-crafted
features from class, Canny edges [1] and SIFT [2], with a linear SVM. It runs on the same images,
camera-grouped split and metrics as the deep models in [../../deep_learning/](../../deep_learning/),
so the two can be compared directly.

Author: Jonathan Gregory.

## Method

Each image (GT crop, detected crop or full frame, letterboxed to a square) is converted to
grayscale and resized to 256×256.

| Features | Details | Dim |
|---|---|---|
| Dense RootSIFT bag of visual words | SIFT descriptors on a regular grid (8 px step, 16 px keypoints) with the RootSIFT normalization; a 256-word k-means codebook built from **training images only**; a 1×1 + 2×2 spatial pyramid; power and L2 normalized | 1,280 |
| Canny edge orientation histograms | Canny edges with thresholds set from the image median; on a 4×4 grid, a 9-bin gradient-orientation histogram of the edge pixels plus edge density per cell | 160 |

The two feature sets are standardized, concatenated and classified with a linear SVM. The SVM's
C and class weighting are chosen on val. Targets are the 3-class competition label and each
binary task.

## Files

| File | Purpose |
|---|---|
| `classical_compare.py` | Feature extraction (parallel, cached), codebook, SVM selection on val, test scoring, per-image test predictions |

Detected crops are classified by `deep_learning/detected_crops.py --classifiers classical_sift+canny`,
which reuses this module's codebook and SVM.

## Usage

Run from the repository root after the shared data prep
(`python deep_learning/deer_classifier.py split build`). The script parallelizes itself, so set
BLAS to one thread:

```bash
OMP_NUM_THREADS=1 python baselines/classical_classification/classical_compare.py
OMP_NUM_THREADS=1 python deep_learning/detected_crops.py evaluate --detector yolo --classifiers classical_sift+canny
```

Outputs: `output/experiments/classical.csv` and `output/predictions/classical_*__test.csv`.

## Results (748-image held-out test, Kaggle macro F1)

| Features | Full frame | GT crop | YOLO-detected crop | Haar (tuned)-detected crop |
|---|---|---|---|---|
| SIFT | 0.446 | 0.474 | – | – |
| Canny | 0.414 | 0.439 | – | – |
| SIFT + Canny | 0.441 | 0.480 | 0.499 | 0.390 |

- Cropping helps, but the classical pipeline stays far below the deep models (about 0.83).
- Classifying one image takes 79 ms on one CPU core, and the model is 0.2 MB.

Full comparison: [../../RESULTS.md](../../RESULTS.md).

## References

1. J. Canny, "A Computational Approach to Edge Detection," IEEE TPAMI, 1986.
2. D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints," IJCV, 2004.
3. R. Arandjelović and A. Zisserman, "Three things everyone should know to improve object retrieval" (RootSIFT), CVPR 2012.
