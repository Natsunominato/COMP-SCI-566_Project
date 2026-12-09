"""Figure of the SIFT + Canny SVM pipeline on one test crop.

Panels: grayscale input, dense SIFT grid, visual-word map with the 2x2
pyramid, Canny edges with the 4x4 histogram grid, and the saved SVM's
prediction. Writes results/figures/classical_pipeline.png.
"""
import sys
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baselines" / "classical_classification"))
import classical_compare as cc  # noqa: E402

IMAGE = "SSWI000000015901638A.jpg"


def main():
    gray = cc.load_gray(str(ROOT / "output" / "images" / "crop" / IMAGE))
    xy, desc = cc.dense_rootsift(gray)
    centers = np.load(ROOT / "output" / "classical" / "crop" / "codebook.npy")
    words = (((desc ** 2).sum(1)[:, None] - 2 * desc @ centers.T
              + (centers ** 2).sum(1)[None, :]).argmin(1))
    n = int(round(np.sqrt(len(words))))
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    med = float(np.median(blur))
    edges = cv2.Canny(blur, int(max(0, 0.66 * med)), int(min(255, 1.33 * med)))

    bow, canny = cc._encode((str(ROOT / "output" / "images" / "crop" / IMAGE), centers))
    clf = joblib.load(ROOT / "output" / "classical" / "crop" / "svm_sift+canny_comp.joblib")
    pred = clf.predict(np.hstack([bow, canny])[None])[0]

    scores = clf.decision_function(np.hstack([bow, canny])[None])[0]
    names = {"ADULT_ANTLERED": "Buck", "ADULT_ANTLERLESS": "Doe", "YOUNG_ANTLERLESS": "Fawn"}

    sns.set_theme(style="white", palette="colorblind")
    fig, axes = plt.subplots(1, 5, figsize=(18, 4), dpi=200,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.9]})
    s = cc.SIZE

    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("1. Grayscale crop")

    axes[1].imshow(gray, cmap="gray")
    axes[1].scatter(xy[:, 0], xy[:, 1], s=1.5, c="#ffb000")
    axes[1].set_title("2. Dense SIFT")

    axes[2].imshow(words.reshape(n, n), cmap="tab20", interpolation="nearest",
                   extent=(0, s, s, 0))
    axes[2].set_title("3. Visual words")

    axes[3].imshow(255 - edges, cmap="gray")
    axes[3].set_title("4. Canny edges")

    for ax in axes[:4]:
        ax.set_xticks([])
        ax.set_yticks([])

    ax = axes[4]
    labels = [names[c] for c in clf.classes_]
    colors = [sns.color_palette()[0] if c == pred else "#bbbbbb" for c in clf.classes_]
    ax.barh(labels, scores, color=colors)
    ax.axvline(0, color="#444444", lw=1)
    ax.invert_yaxis()
    ax.set_xlabel("SVM score")
    ax.set_title("5. Linear SVM")
    sns.despine(ax=ax, left=True)
    ax.tick_params(axis="y", length=0)

    fig.tight_layout()
    out = ROOT / "results" / "figures" / "classical_pipeline.png"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
