"""Bar charts for the slides: 3-class F1 (full frame vs GT crop) and speed.

Numbers are copied from RESULTS.md (748-image test split). Writes PNGs to
results/figures/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

OUT = Path(__file__).resolve().parents[1] / "results" / "figures"

F1 = pd.DataFrame([
    ("SIFT + Canny SVM", "Full frame", 0.441),
    ("SIFT + Canny SVM", "GT crop", 0.480),
    ("ResNet18 age + antler", "Full frame", 0.606),
    ("ResNet18 age + antler", "GT crop", 0.729),
    ("YOLO11n-cls age + antler", "Full frame", 0.630),
    ("YOLO11n-cls age + antler", "GT crop", 0.746),
    ("DINOv2-B frozen + logistic probe", "Full frame", 0.781),
    ("DINOv2-B frozen + logistic probe", "GT crop", 0.814),
], columns=["Method", "Input", "F1"])

SPEED = pd.DataFrame([
    ("SIFT + Canny SVM", 0.480, None, 79.4),
    ("ResNet18 age + antler", 0.729, 1.9, 8.5),
    ("YOLO11m-cls age + YOLO11s-cls antler", 0.777, 2.9, 13.0),
    ("DINOv2-B frozen + logistic probe", 0.814, 16.8, 551.3),
    ("DINOv2-B fine-tuned", 0.825, 16.8, 557.0),
    ("EVA-02-B fine-tuned", 0.826, 22.7, 586.6),
], columns=["Method", "F1", "GPU ms/img", "CPU ms/img"])


def f1_chart():
    fig, ax = plt.subplots(figsize=(10, 5), dpi=200)
    sns.barplot(F1, x="F1", y="Method", hue="Input", ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", padding=3, fontsize=9)
    ax.set(xlim=(0, 1), xlabel="3-class macro F1", ylabel="")
    ax.set_title("3-class macro F1: full frame vs GT crop", loc="left")
    sns.move_legend(ax, "lower right", bbox_to_anchor=(1, 1), ncol=2, title="", frameon=False)
    sns.despine(left=True)
    fig.tight_layout()
    fig.savefig(OUT / "f1_full_vs_crop.png")
    plt.close(fig)


def speed_chart():
    df = SPEED.assign(Label=SPEED.Method + "  (F1 " + SPEED.F1.map("{:.3f}".format) + ")")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=200, sharey=True)
    for ax, col, title in ((axes[0], "GPU ms/img", "GPU, batch 1"),
                           (axes[1], "CPU ms/img", "CPU, 8 threads")):
        sns.barplot(df.fillna({col: 0}), x=col, y="Label", color=sns.color_palette()[0], ax=ax)
        ax.bar_label(ax.containers[0], labels=[f"{v:g}" if pd.notna(v) else "CPU only" for v in df[col]],
                     padding=3, fontsize=9)
        ax.set(title=title, xlabel="ms per image", ylabel="")
        ax.set_xlim(0, df[col].max() * 1.18)
    sns.despine(left=True)
    fig.suptitle("Classifier inference time per image", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "speed.png")
    plt.close(fig)


def haar_chart():
    df = pd.DataFrame([
        ("Original config", "AP@0.5", 0.031), ("Original config", "Precision", 0.110),
        ("Original config", "Recall", 0.123), ("Tuned on val", "AP@0.5", 0.063),
        ("Tuned on val", "Precision", 0.268), ("Tuned on val", "Recall", 0.029),
    ], columns=["Config", "Metric", "Score"])
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    sns.barplot(df, x="Metric", y="Score", hue="Config", ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", padding=3, fontsize=9)
    ax.set(ylim=(0, 0.3), xlabel="", ylabel="")
    ax.set_title("Haar + SVM detector, IoU 0.5", loc="left")
    sns.move_legend(ax, "lower right", bbox_to_anchor=(1, 1), ncol=2, title="", frameon=False)
    sns.despine(left=True)
    fig.tight_layout()
    fig.savefig(OUT / "haar_detection.png")
    plt.close(fig)


def box_chart():
    age = pd.DataFrame([("Provided box", 0.798), ("Pad 10%", 0.800), ("Pad 20%", 0.792)],
                       columns=["Box", "F1"])
    det = pd.DataFrame([("Provided box", 0.814), ("YOLO11s box", 0.813), ("Haar box (tuned)", 0.556)],
                       columns=["Box", "F1"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=200)
    for ax, df, title, color in (
            (axes[0], age, "ResNet18 age macro F1", sns.color_palette()[0]),
            (axes[1], det, "DINOv2-B probe 3-class macro F1", sns.color_palette()[1])):
        sns.barplot(df, x="F1", y="Box", color=color, ax=ax)
        ax.bar_label(ax.containers[0], fmt="%.3f", padding=3, fontsize=9)
        ax.set(xlim=(0, 1), xlabel="", ylabel="")
        ax.set_title(title, loc="left")
    sns.despine(left=True)
    fig.tight_layout()
    fig.savefig(OUT / "box_robustness.png")
    plt.close(fig)


def detector_chart():
    df = pd.DataFrame([
        ("Haar + SVM (tuned)", "AP@0.5", 0.063), ("Haar + SVM (tuned)", "Precision", 0.268),
        ("Haar + SVM (tuned)", "Recall", 0.029), ("YOLO11s", "AP@0.5", 0.998),
        ("YOLO11s", "Precision", 0.982), ("YOLO11s", "Recall", 0.996),
    ], columns=["Detector", "Metric", "Score"])
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    sns.barplot(df, x="Metric", y="Score", hue="Detector", ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", padding=3, fontsize=9)
    ax.set(ylim=(0, 1.08), xlabel="", ylabel="")
    ax.set_title("Deer detection, IoU 0.5", loc="left")
    sns.move_legend(ax, "lower right", bbox_to_anchor=(1, 1), ncol=2, title="", frameon=False)
    sns.despine(left=True)
    fig.tight_layout()
    fig.savefig(OUT / "detector_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="colorblind")
    f1_chart()
    speed_chart()
    haar_chart()
    box_chart()
    detector_chart()
    print("wrote", *sorted(p.name for p in OUT.glob("*.png")))
