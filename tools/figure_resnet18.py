"""ResNet18 baseline charts in the same style as tools/make_figures.py.

  resnet18_age.png     age task: macro F1, macro precision, macro recall, accuracy
  resnet18_antler.png  antler task: antlered-class F1, precision, recall, and accuracy
  resnet18_bbox.png    age model under box perturbations (macro F1, young recall)

Per-task predictions are read from output/predictions/resnet18_pair_*_s{seed}__test.csv
(the age and antler predictions written by tools/resnet18_pair_predictions.py).
Bars are means over seeds 42 to 44; error bars are the standard deviation.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
SEEDS = (42, 43, 44)
INPUTS = {"full": "Full frame", "crop": "GT crop"}


def task_metrics():
    truth = pd.read_csv(ROOT / "output" / "test.csv").set_index("filename")
    rows = []
    for seed in SEEDS:
        for mode, name in INPUTS.items():
            p = pd.read_csv(ROOT / "output" / "predictions" / f"resnet18_pair_{mode}_s{seed}__test.csv")
            p = p.set_index("filename").reindex(truth.index)
            parts = p.pred.str.split("_", expand=True)
            for task, col, pred in (("age", "age_status", parts[0]), ("antler", "antler_status", parts[1])):
                y = truth[col].str.upper()
                if task == "age":
                    avg, pos, pre = "macro", 1, "Macro "
                else:  # antlered class, as in J. Chen's results table
                    avg, pos, pre = "binary", "ANTLERED", ""
                pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average=avg, pos_label=pos,
                                                                zero_division=0)
                names = (f"{pre}F1", f"{pre}precision", f"{pre}recall") if pre else ("F1", "Precision", "Recall")
                for metric, v in zip(names + ("Accuracy",), (f1, pr, rc, accuracy_score(y, pred))):
                    rows.append(dict(task=task, seed=seed, Input=name, Metric=metric, Score=v))
    return pd.DataFrame(rows)


def metric_chart(df, task, title):
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=200)
    sns.barplot(df[df.task == task], x="Metric", y="Score", hue="Input", errorbar="sd",
                capsize=0.1, err_kws={"linewidth": 1}, ax=ax)
    stats = df[df.task == task].groupby(["Input", "Metric"], sort=False).Score.agg(["mean", "std"])
    for c, name in zip(ax.containers, INPUTS.values()):
        for bar, t in zip(c, ax.get_xticklabels()):
            m, sd = stats.loc[(name, t.get_text())]
            ax.text(bar.get_x() + bar.get_width() / 2, m + sd + 0.015, f"{m:.3f}",
                    ha="center", va="bottom", fontsize=9)
    ax.set(ylim=(0, 1), xlabel="", ylabel="", )
    ax.set_title(title, loc="left")
    sns.move_legend(ax, "lower right", bbox_to_anchor=(1, 1), ncol=2, title="", frameon=False)
    sns.despine(left=True)
    fig.tight_layout()
    fig.savefig(OUT / f"resnet18_{task}.png")
    plt.close(fig)


def bbox_chart():
    s = pd.read_csv(ROOT / "output" / "team" / "age_bbox_summary.csv")
    names = {"gt": "Provided box", "pad10": "Pad 10%", "pad20": "Pad 20%", "shrink10": "Shrink 10%",
             "left10": "Left 10%", "right10": "Right 10%", "up10": "Up 10%", "down10": "Down 10%"}
    s = s[s.condition.isin(names)].assign(Box=lambda d: d.condition.map(names))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=200, sharey=True)
    color = sns.color_palette()[1]
    for ax, col, title in ((axes[0], "macro_f1", "Age macro F1"), (axes[1], "young_recall", "Young recall")):
        sns.barplot(s, x=f"{col}_mean", y="Box", color=color, ax=ax)
        ax.errorbar(s[f"{col}_mean"], np.arange(len(s)), xerr=s[f"{col}_std"], fmt="none",
                    ecolor="#444444", lw=1, capsize=3)
        ax.bar_label(ax.containers[0], labels=[f"{v:.3f}" for v in s[f"{col}_mean"]],
                     padding=14, fontsize=9)
        ax.set(xlim=(0, 1), xlabel="", ylabel="")
        ax.set_title(title, loc="left")
    sns.despine(left=True)
    fig.suptitle("ResNet18 age model, GT crop with perturbed boxes", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "resnet18_bbox.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="colorblind")
    df = task_metrics()
    metric_chart(df, "age", "ResNet18 age (adult vs young): full frame vs GT crop")
    metric_chart(df, "antler", "ResNet18 antler, antlered class: full frame vs GT crop")
    bbox_chart()
    print(df.groupby(["task", "Input", "Metric"]).Score.agg(["mean", "std"]).round(3))


def antler_table(df):
    """Per-seed antlered-class table (J. Chen's layout) plus the mean of 3 seeds."""
    import json
    team = ROOT / "output" / "team"
    d = df[df.task == "antler"].pivot_table(index=["seed", "Input"], columns="Metric", values="Score")
    rows = []
    for seed in SEEDS:
        for mode, name in INPUTS.items():
            res = team / f"antler_shared_s{seed}" / f"resnet18_{'gt_crop' if mode == 'crop' else 'full'}_antler"
            thr = json.loads((res / "results.json").read_text())["threshold"]
            m = d.loc[(seed, name)]
            rows.append([f"Seed {seed}", name, f"{thr:.2f}"]
                        + [f"{m[k]:.3f}" for k in ("F1", "Precision", "Recall", "Accuracy")])
    for name in INPUTS.values():
        g = d.xs(name, level="Input")
        rows.append(["Mean", name, ""] + [f"{g[k].mean():.3f} ± {g[k].std():.3f}"
                                          for k in ("F1", "Precision", "Recall", "Accuracy")])
    cols = ["Run", "Input", "Threshold", "F1", "Precision", "Recall", "Accuracy"]
    fig, ax = plt.subplots(figsize=(10, 3.4), dpi=200)
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center",
                 colWidths=[0.1, 0.13, 0.11, 0.165, 0.165, 0.165, 0.165])
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.5)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.visible_edges = "B"
        if r == 0:
            cell.set_text_props(weight="bold")
        elif rows[r - 1][0] == "Mean":
            cell.set_facecolor("#f2f2f2")
    fig.tight_layout()
    fig.savefig(OUT / "resnet18_antler_table.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    sns.set_theme(style="whitegrid", palette="colorblind")
    antler_table(task_metrics())
