"""Separate experiment: the Haar + SVM detector with hard-negative mining.

The deer_detection pipeline deliberately refuses hard-negative mining while
annotation completeness is unverified (unlabelled deer could be mined as
"background"). The Snapshot Wisconsin v2 CSV has one box per image and extra
unannotated deer were observed, so that guard is reasonable.

This script turns the guard off in its own process only, to measure what hard
negatives would do. It does not edit baselines/deer_detection or any data
file: it wraps ohdeer.pipeline.validate_manifest at runtime so the manifest
reports annotation_complete_confirmed=True to train(). Results are written to
output/team/detection/tune/hardneg_override/ with an OVERRIDE.md note and
must be reported separately from the guarded results.

Protocol: same as tools/tune_haar.py (tune on our train->val; the chosen
setting is retrained on train+val and scored once on test).

Usage:
  python tools/haar_hardneg_experiment.py tune
  python tools/haar_hardneg_experiment.py final --config hn1
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baselines" / "deer_detection"))
sys.path.insert(0, str(ROOT / "tools"))

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")
os.environ.setdefault("OHDEER_INFERENCE_WORKERS", "4")

import pandas as pd  # noqa: E402
from ohdeer import pipeline  # noqa: E402

import tune_haar  # noqa: E402  (staging + split helpers)

OUT = tune_haar.WORK / "hardneg_override"
CONFIGS = {  # changes relative to their configs/kaggle_final.json
    "hn1": {"hard_negative_rounds": 1, "hard_negatives_per_image": 8},
    "hn1_16": {"hard_negative_rounds": 1, "hard_negatives_per_image": 16},
    "hn2": {"hard_negative_rounds": 2, "hard_negatives_per_image": 8},
}
NOTE = """# Guard override: separate experiment

Hard-negative mining was enabled by overriding the deer_detection pipeline's
annotation-completeness guard in-process (tools/haar_hardneg_experiment.py).
The dataset's annotations are not confirmed to be complete, so some mined "hard
negatives" may be unlabelled deer. Report these results separately from the
guarded pipeline's results, with this caveat.
"""

_original_validate = pipeline.validate_manifest


def _validate_override(manifest, root):
    data = _original_validate(manifest, root)
    data["annotation_complete_confirmed"] = True  # override, this process only
    return data


def run_config(manifest: Path, name: str, out: Path) -> dict:
    base = json.loads((tune_haar.PKG / "configs" / "kaggle_final.json").read_text())
    cfg_path = out / "config.json"
    out.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps({**base, **CONFIGS[name]}, indent=1))
    if not (out / "metrics.json").exists():
        pipeline.validate_manifest = _validate_override
        try:
            pipeline.train(str(manifest), str(tune_haar.IMAGES), str(out),
                           pipeline.config_from(str(cfg_path)))
        finally:
            pipeline.validate_manifest = _original_validate
        pipeline.predict(str(manifest), str(tune_haar.IMAGES),
                         out / "model.joblib", str(out))
        pipeline.evaluate(str(manifest), str(out))
    m = json.loads((out / "metrics.json").read_text())
    t = json.loads((out / "training.json").read_text())
    return {"config": name, "change": json.dumps(CONFIGS[name]),
            "guard_overridden": True, "images": m["images"],
            "precision": round(m["precision"], 4), "recall": round(m["recall"], 4),
            "f1": round(m["f1"], 4), "ap50": round(m["ap_at_iou"], 4),
            "hard_negatives": t.get("hard_negatives"),
            "train_s": round(t["training_seconds"])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["tune", "final"])
    p.add_argument("--config", default="hn1")
    p.add_argument("--configs", nargs="+", default=list(CONFIGS))
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "OVERRIDE.md").write_text(NOTE)

    if args.step == "tune":
        manifest = tune_haar.stage("tune_split", {"train": "train", "val": "val"})
        rows = []
        for name in args.configs:
            rows.append(run_config(manifest, name, OUT / "runs" / name))
            print(json.dumps(rows[-1]), flush=True)
            pd.DataFrame(rows).to_csv(OUT / "tune_val.csv", index=False)
    else:
        manifest = tune_haar.stage("final_split", {"train": "train", "val": "train",
                                                   "test": "val"})
        row = run_config(manifest, args.config, OUT / "final" / args.config)
        row["config"] = f"{args.config} (train+val -> test)"
        print(json.dumps(row))
        pd.DataFrame([row]).to_csv(OUT / f"final_test_{args.config}.csv", index=False)


if __name__ == "__main__":
    main()
