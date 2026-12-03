# Haar and linear SVM deer localization baseline

This adapts the detection framework from CS566 Lecture 11 Face Detection:
multi-scale windows, Haar rectangle contrasts, integral images and an SVM.
Its performance on deer must be measured; a face-detection lecture is not
evidence that the selected feature bank will work well on deer.

## Method

Images are converted to grayscale and optionally downscaled to a maximum
side of 960 pixels by default (480 in the corrected pilot). A seeded bank of 256 Haar templates on an 8x8 relative
grid contains horizontal/vertical two-rectangle, three-rectangle, and
checkerboard patterns. Each feature combines rectangle MEANS and is divided
by the standard deviation of its candidate window. Rectangle means, rather
than sums, keep feature scale comparable across window sizes. Integral
images and squared integral images make these computations efficient.

Provided deer reference boxes and high-overlap jittered boxes supply positives.
The corrected pilot also samples up to eight actual scan windows per reference
box with IoU >= 0.6 to reduce train/inference mismatch.
Random windows supply negatives only if both their IoU and their covered
fraction are at most 0.05 against every deer box. Incomplete annotations
invalidate this assumption. Windows smaller than the feature grid after
downscaling are skipped and small deer may therefore be missed.

A StandardScaler and a linear SVM are fitted on TRAINING features only. The
generic default uses balanced class weights and one round of training-only
hard-negative mining. The corrected Kaggle pilot instead uses an unweighted
SVM, 64 sampled background windows per training image, and NO hard-negative
mining because reference annotations are not confirmed complete. Background
sampling remains an explicit noisy-label assumption. Validation images are
never mined.

At inference, a fixed grid of window widths, aspect ratios and locations
is scored, followed by IoU-based NMS. These windows, contrast normalization,
jitter, hard-negative mining and NMS are explicit implementation choices,
not claims that all are described in the lecture. SVM decision values are
margins rather than calibrated probabilities. Boxes are mapped back to
the original image coordinate system before export.

## Evaluation

Use held-out images and score-descending one-to-one matching at IoU >= .5.
Duplicate detections are false positives; images with no detections still
contribute false negatives. Report precision/recall/F1 at score >= 0, plus
all-points interpolated AP at IoU .5 from saved detections. Saved detections
are post-NMS, have score >= -2, and are capped at 100/image. These limits
are recorded; this AP is not COCO mAP or an unlimited-proposal estimate.

Runtime includes image read, preprocessing, integral/feature computation,
SVM scoring and NMS. It excludes model loading and visualization writes.
Report hardware, versions, image/window counts, and mean/median seconds;
GPU availability does not automatically accelerate this implementation.

Green boxes in examples are provided references, red boxes are detections at the
operating threshold. Parameters and thresholds may be selected on val,
but then a separate untouched test set is needed for an unbiased final
performance claim. No held-out Kaggle labels are guessed or fabricated.

## Current validation boundary

`demo` generates geometric silhouettes to verify software only. Its F1,
AP and timing MUST NOT be reported as Kaggle deer results. Initial delivery had no real dataset. The v2 download has now been inspected
and can use the dedicated adapter. Its single supplied box per image is not
complete ground truth. The kaggle_pilot and kaggle_corrected configurations explicitly
permits noisy background, disables hard-negative mining, and evaluates only
a seeded subset. See docs/ERROR_ANALYSIS.md for the corrected real-data results;
do not generalize a pilot to a full-dataset or clean-ground-truth benchmark.


## Final experiment protocol

The final component decodes all 4,880 images and excludes the one JPEG with a
broken pixel stream. The original training partition supplies 3,696 usable
images from 420 camera groups. Original validation cameras represented in the
recorded midterm inference history supply 908 development images from 46 groups.
The remaining 275 images from 60 groups form the final test. IDs, image hashes
and camera IDs must be disjoint. This is a component-specific split and differs
from the age and deep-learning classification splits.

The final configuration keeps 256 Haar features, maximum image side 480,
scan-aligned positive windows and up to 64 sampled negative windows per image.
A linear SVM uses 39,877 positive and 235,387 negative windows. Hard-negative
mining remains disabled because background labels are not confirmed complete.
The score threshold -0.041695 maximizes development F1; it was frozen before
final testing. Both the zero threshold and this development-selected threshold
are reported, without choosing the better test operating point afterward.

Final reference-box AP at IoU 0.5 is 0.042675. At the development-selected
threshold, TP=38, FP=359, FN=237, precision=.095718, recall=.138182,
and F1=.113095. The threshold increased test recall without improving test F1
relative to threshold zero. A separate 20-image serial benchmark averaged
0.746 seconds/image; parallel worker latency is recorded separately. Frozen
historical models were tested descriptively on the same images, without retuning.
See results/final for metric files and quantitative curves.

Camera selection is based on recorded prior evaluations and favors less
frequently sampled camera groups; it is not a fresh random sample of the whole
dataset. One split and one training seed were evaluated. Missing annotations,
limited negative labels and absent empty-scene evaluation restrict interpretation.
Unlabeled inference and the downstream CSV interface work, but joint age/antler
classification has not been evaluated for this detector.
