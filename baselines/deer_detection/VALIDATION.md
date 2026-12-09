# Validation status

## Final component experiment

- All 18 unit and regression tests passed locally.
- A complete synthetic final-protocol check passed: strict partitioning,
  training, development-only calibration, final evaluation, export and
  rejection of a repeated completed final evaluation.
- Serial and two-worker synthetic prediction CSV files were byte-identical.
- Unlabeled-image inference passed on synthetic data and two actual images.
- The 4,880-image dataset was strictly decoded; one corrupt JPEG was excluded.
- The real experiment trained on 3,696 images, selected the operating threshold
  using 908 development images, and evaluated 275 images from 60 reserved camera
  groups. IDs, camera groups and exact image hashes were checked for isolation.
- The final test threshold was not tuned on test outcomes. Frozen historical
  models were evaluated descriptively on the same test without choosing settings.
- At the development-selected threshold: TP=38, FP=359, FN=237,
  precision=.095718, recall=.138182, F1=.113095, AP@0.5=.042675.
- The notebook's nine default-mode code cells passed in a fresh local kernel.
  Its final-mode code branch also passed nine cells using a synthetic fixture
  in place of dataset preparation. This is not Google-hosted Colab execution.
- The current age adapter's CSV parser accepted the exported target boxes.
  No classifier checkpoint was available; no joint age/antler inference ran.

## Interpretation and remaining boundaries

Provided annotations may omit deer; these are reference-box agreement metrics.
Background sampling uses acknowledged noisy labels. No empty-scene evaluation,
repeated-seed study, independent joint classifier score or exhaustive annotation
verification is claimed. The component split differs from the age experiment.

The GitHub Actions workflow runs the unit suite and synthetic checks on pushes
and pull requests. Consult the PR checks for the latest remote run status.
No live website publication or Google-hosted notebook execution is claimed.

Raw logs, exact manifests, model files and per-image outputs are local under
outputs/final. Portable aggregate results are under results/final. See
METHOD.md in docs for full methods and measured results.
