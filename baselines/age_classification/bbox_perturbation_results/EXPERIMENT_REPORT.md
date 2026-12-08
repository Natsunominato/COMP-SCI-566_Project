**Checkpoint consistency check:** PASS (matches all original GT predictions).

# CS 566 â€” Bounding-box perturbation (actual inference results)

- Test examples: **732** (fixed original image-level test list)
- Crop checkpoint: locally saved ResNet18 GT-crop weights (not distributed).
- Same frozen crop-trained ResNet18 checkpoint for every condition; **no retraining**.
- The GT condition uses the exact box rounding and 224Ã—224 preprocessing from the original project.
- `pad10` adds 10% of GT width/height on *each* side (total +20% per dimension); `pad20` adds 20% each side.
- `shrink10` reduces original width/height by 10%; directional shifts move the box center by 10% of the corresponding GT dimension.
- Boxes are clipped to image bounds. Test set is the *original image-level split*, not held-out camera locations.

| Input box | Macro-F1 | Î”F1 vs GT | Young recall | Î”recall vs GT | Mean IoU | Fix / Harm vs GT |
|---|---:|---:|---:|---:|---:|---|
| gt | 0.8282 | +0.0000 | 0.6096 | +0.0000 | 1.000 | 0 / 0 |
| pad10 | 0.8048 | -0.0234 | 0.5411 | -0.0685 | 0.743 | 6 / 12 |
| pad20 | 0.7611 | -0.0672 | 0.4452 | -0.1644 | 0.584 | 9 / 27 |
| shrink10 | 0.8147 | -0.0135 | 0.6164 | +0.0068 | 0.810 | 5 / 13 |
| left10 | 0.8301 | +0.0019 | 0.6096 | +0.0000 | 0.831 | 2 / 1 |
| right10 | 0.8185 | -0.0097 | 0.5959 | -0.0137 | 0.831 | 4 / 8 |
| up10 | 0.8437 | +0.0155 | 0.6370 | +0.0274 | 0.819 | 11 / 5 |
| down10 | 0.8053 | -0.0230 | 0.5822 | -0.0274 | 0.852 | 7 / 17 |

## Interpretation
Use the per-condition changes to assess sensitivity to inaccurate detector boxes. This is **simulated localization error**, not a measured YOLO/MegaDetector pipeline.
Do not infer statistical significance from small deltas without a corresponding uncertainty analysis.
Report Young recall alongside overall accuracy and macro-F1; adult/young are imbalanced.
Because image scale, occlusion, and context change with the box, the experiment does not isolate background information alone.

## Provenance
This report was generated automatically from raw JPEGs and saved ResNet18 checkpoint. No synthetic scores were used.

