# Final component results

metrics.json and metrics.csv contain measured held-out results. The PNG files
contain quantitative plots only. See ../../docs/METHOD.md and ../../README.md
for methods, partition provenance, limitations and integration status. Raw
images, model weights and per-image outputs remain local under outputs/final.

![Precision-recall curve on the held-out camera test](precision_recall.png)

![Frozen operating points on the same held-out test](operating_points.png)

Both operating points share the same saved ranking and AP. The threshold was
selected using development data, not this test. SVM scores are margins, not
probabilities. Historical model comparisons use the same final test images.
