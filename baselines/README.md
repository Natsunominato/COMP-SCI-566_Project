# Baselines

These are the team's baseline components. Each folder is self-contained, with its own README,
code and results. All four are evaluated on the team's shared camera-grouped split
([../splits/team_split.csv](../splits/team_split.csv)). The classmates' baselines were also
rerun in their original protocols to confirm their reported numbers. The deep-learning
pipelines they are compared with are in [../deep_learning/](../deep_learning/).

| Folder | Task | Method | Author |
|---|---|---|---|
| [deer_detection/](deer_detection/README.md) | Deer localization | Haar rectangle features + linear SVM, sliding windows + NMS | Yutong Yang |
| [age_classification/](age_classification/README.md) | Adult vs young | ImageNet ResNet18 fine-tuned on full frames vs GT crops; bounding-box robustness study | Jiatong Yan |
| [antler_classification/](antler_classification/README.md) | Antlered vs antlerless | ImageNet ResNet18 fine-tuned on full frames vs GT crops | Jacky Chen |
| [classical_classification/](classical_classification/README.md) | 3-class + age + antler | Dense SIFT bag of words + Canny edge histograms + linear SVM | Jonathan Gregory |

Results on the shared split's 748 test images:

| Baseline | Full frame | GT crop |
|---|---|---|
| Age ResNet18, age macro F1 (3 seeds) | 0.742 ± 0.012 | 0.798 ± 0.009 |
| Antler ResNet18, antler macro F1 (3 seeds) | 0.692 ± 0.023 | 0.812 ± 0.019 |
| ResNet18 age + antler pair, Kaggle 3-class macro F1 (3 seeds) | 0.606 ± 0.009 | 0.729 ± 0.012 |
| SIFT + Canny SVM, Kaggle 3-class macro F1 | 0.441 | 0.480 |

| Detector | AP@0.5 | Precision | Recall |
|---|---|---|---|
| Haar + linear SVM (configuration tuned on val) | 0.063 | 0.268 | 0.029 |

The runner scripts in [../tools/](../tools/) apply the shared split to the classmates' code
without modifying it:
- [tune_haar.py](../tools/tune_haar.py) and [haar_hardneg_experiment.py](../tools/haar_hardneg_experiment.py) for the detector
- [run_antler_shared.py](../tools/run_antler_shared.py) for the antler baseline
- [run_age_bbox_shared.py](../tools/run_age_bbox_shared.py) for the bounding-box study
- [export_team_split.py](../tools/export_team_split.py), which writes the split in each component's format

The full comparison is in [../RESULTS.md](../RESULTS.md).
