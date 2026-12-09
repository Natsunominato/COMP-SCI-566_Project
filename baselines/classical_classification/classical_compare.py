"""Classical (non-deep) age/antler classifiers: dense SIFT + Canny edge features.

Implements the proposal's classical track (Canny [Canny 1986], SIFT [Lowe 2004])
on the same images, camera-grouped split and metrics as the deep pipelines:

  SIFT   dense RootSIFT on a grid -> bag of visual words (k-means codebook
         from training images only) with a 1x1 + 2x2 spatial pyramid
  Canny  Canny edges (median-based thresholds); histogram of gradient
         orientation at edge pixels + edge density on a 4x4 grid
  Head   linear SVM on [SIFT | Canny | both]; C and class weighting chosen on
         val. Targets: the 3-class Kaggle label (ADULT_ANTLERED /
         ADULT_ANTLERLESS / YOUNG_ANTLERLESS) and each binary task.

Inputs: output/images/{crop,full}/ (letterboxed squares from
`deer_classifier.py build`), output/{train,val,test}.csv.

Usage:
  python baselines/classical_classification/classical_compare.py                 # crop + full, all feature sets
  python baselines/classical_classification/classical_compare.py --variants crop --workers 4
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deep_learning"))
from deer_classifier import DEFAULT_OUT_DIR, SPLITS, TASKS  # noqa: E402  (shared split)

SIZE = 256          # images are resized to SIZE x SIZE grayscale
STEP, KP_SIZE = 8, 16  # dense SIFT grid spacing / keypoint diameter (px)
K = 256             # visual words
GRID = 4            # Canny histogram grid (GRID x GRID cells)
BINS = 9            # unsigned orientation bins (0-180 deg)
COMP_CLASSES = ["ADULT_ANTLERED", "ADULT_ANTLERLESS", "YOUNG_ANTLERLESS"]


def load_gray(path: str) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def dense_rootsift(gray: np.ndarray):
    """RootSIFT descriptors on a regular grid; returns (xy, desc)."""
    sift = cv2.SIFT_create()
    half = KP_SIZE // 2
    kps = [cv2.KeyPoint(float(x), float(y), KP_SIZE)
           for y in range(half, SIZE - half + 1, STEP)
           for x in range(half, SIZE - half + 1, STEP)]
    kps, desc = sift.compute(gray, kps)
    desc = desc / (desc.sum(1, keepdims=True) + 1e-7)   # L1 ...
    desc = np.sqrt(desc).astype(np.float32)             # ... + sqrt = RootSIFT
    xy = np.array([k.pt for k in kps], dtype=np.float32)
    return xy, desc


def canny_features(gray: np.ndarray) -> np.ndarray:
    """Orientation histograms of Canny edge pixels + edge density per cell."""
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    med = float(np.median(blur))
    edges = cv2.Canny(blur, int(max(0, 0.66 * med)), int(min(255, 1.33 * med))) > 0
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)
    mag = np.hypot(gx, gy)
    cell = SIZE // GRID
    feats = []
    for i in range(GRID):
        for j in range(GRID):
            sl = (slice(i * cell, (i + 1) * cell), slice(j * cell, (j + 1) * cell))
            e = edges[sl]
            h, _ = np.histogram(ang[sl][e], bins=BINS, range=(0, 180),
                                weights=mag[sl][e])
            feats.append(h / (h.sum() + 1e-7))
            feats.append([e.mean()])
    return np.concatenate(feats).astype(np.float32)


def _sample_descriptors(args):
    path, n, seed = args
    _, desc = dense_rootsift(load_gray(path))
    rng = np.random.default_rng(seed)
    return desc[rng.choice(len(desc), size=min(n, len(desc)), replace=False)]


def _encode(args):
    """BoVW spatial-pyramid histogram + Canny features for one image."""
    path, centers = args
    gray = load_gray(path)
    xy, desc = dense_rootsift(gray)
    d2 = ((desc ** 2).sum(1)[:, None] - 2 * desc @ centers.T
          + (centers ** 2).sum(1)[None, :])
    words = d2.argmin(1)
    hists = [np.bincount(words, minlength=K)]
    half = SIZE / 2
    for qy in (0, 1):
        for qx in (0, 1):
            m = ((xy[:, 0] >= qx * half) & (xy[:, 0] < (qx + 1) * half)
                 & (xy[:, 1] >= qy * half) & (xy[:, 1] < (qy + 1) * half))
            hists.append(np.bincount(words[m], minlength=K))
    bow = np.concatenate([h / (h.sum() + 1e-7) for h in hists])
    bow = np.sqrt(bow)                                   # power normalisation
    bow /= np.linalg.norm(bow) + 1e-7
    return bow.astype(np.float32), canny_features(gray)


def build_features(out_dir: Path, variant: str, workers: int) -> dict:
    cache = out_dir / "classical" / variant
    files = {s: (cache / f"sift_{s}.npy", cache / f"canny_{s}.npy") for s in SPLITS}
    if all(a.exists() and b.exists() for a, b in files.values()):
        return {s: (np.load(a), np.load(b)) for s, (a, b) in files.items()}
    cache.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images" / variant
    paths = {s: [str(img_dir / f) for f in pd.read_csv(out_dir / f"{s}.csv").filename]
             for s in SPLITS}

    from sklearn.cluster import MiniBatchKMeans

    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        sample = np.concatenate(list(ex.map(
            _sample_descriptors, [(p, 100, i) for i, p in enumerate(paths["train"])],
            chunksize=16)))
    km = MiniBatchKMeans(n_clusters=K, batch_size=4096, n_init=3,
                         random_state=0).fit(sample)
    centers = km.cluster_centers_.astype(np.float32)
    np.save(cache / "codebook.npy", centers)
    print(f"  [{variant}] codebook from {len(sample)} train descriptors "
          f"({time.time() - t0:.0f}s)")
    feats = {}
    for s in SPLITS:
        with ProcessPoolExecutor(workers) as ex:
            enc = list(ex.map(_encode, [(p, centers) for p in paths[s]],
                              chunksize=16))
        sift = np.stack([e[0] for e in enc])
        canny = np.stack([e[1] for e in enc])
        np.save(files[s][0], sift)
        np.save(files[s][1], canny)
        feats[s] = (sift, canny)
        print(f"  [{variant}] {s}: SIFT {sift.shape}, Canny {canny.shape} "
              f"({time.time() - t0:.0f}s)")
    return feats


def comp_labels(df):
    return (df.age_status.str.upper() + "_" + df.antler_status.str.upper()).to_numpy()


def fit_select(Xtr, ytr, Xva, yva, score):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    best = None
    for C in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1):
        for cw in (None, "balanced"):
            clf = make_pipeline(StandardScaler(),
                                LinearSVC(C=C, class_weight=cw, max_iter=20000))
            clf.fit(Xtr, ytr)
            s = score(yva, clf.predict(Xva))
            if best is None or s > best[0]:
                best = (s, clf, C, cw)
    return best


def main() -> None:
    from sklearn.metrics import balanced_accuracy_score, f1_score

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--variants", nargs="+", default=["crop", "full"])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    out = args.out_dir

    def comp_f1(t, pr):
        return f1_score(t, pr, labels=COMP_CLASSES, average="macro", zero_division=0)

    tables = {s: pd.read_csv(out / f"{s}.csv") for s in SPLITS}
    rows = []
    pred_dir = out / "predictions"
    pred_dir.mkdir(exist_ok=True)
    for variant in args.variants:
        feats = build_features(out, variant, args.workers)
        for name, pick in (("sift", lambda f: f[0]), ("canny", lambda f: f[1]),
                           ("sift+canny", lambda f: np.hstack(f))):
            X = {s: pick(feats[s]) for s in SPLITS}
            row = {"variant": variant, "features": name, "dim": X["train"].shape[1]}
            # 3-class Kaggle target
            y = {s: comp_labels(tables[s]) for s in SPLITS}
            val, clf, C, cw = fit_select(X["train"], y["train"], X["val"], y["val"],
                                         comp_f1)
            pred = clf.predict(X["test"])
            row.update(C=C, class_weight=cw or "none", val_comp_f1=round(val, 4),
                       test_comp_f1=round(comp_f1(y["test"], pred), 4))
            pd.DataFrame({"filename": tables["test"].filename, "pred": pred}).to_csv(
                pred_dir / f"classical_{name}_{variant}__test.csv", index=False)
            # binary tasks, each with its own selected head
            for task, (col, _, _) in TASKS.items():
                yb = {s: tables[s][col].str.lower().to_numpy() for s in SPLITS}
                val_b, clf_b, _, _ = fit_select(X["train"], yb["train"], X["val"],
                                                yb["val"], balanced_accuracy_score)
                pb = clf_b.predict(X["test"])
                row[f"test_{task}_bal_acc"] = round(
                    balanced_accuracy_score(yb["test"], pb), 4)
                row[f"test_{task}_macro_f1"] = round(
                    f1_score(yb["test"], pb, average="macro"), 4)
            rows.append(row)
            print(f"--- {variant} {name}: val F1={row['val_comp_f1']:.4f} "
                  f"test F1={row['test_comp_f1']:.4f} | age bal={row['test_age_bal_acc']:.4f}"
                  f" antler bal={row['test_antler_bal_acc']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    path = out / "experiments" / "classical.csv"
    df.to_csv(path, index=False)
    print(df.to_string(index=False))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
