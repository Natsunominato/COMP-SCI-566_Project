"""ViT classifiers on the bbox crops, analogous to the YOLO-cls pipeline.

Same inputs (output/images/crop/*.jpg, letterboxed bbox crops), same
camera-grouped split (output/{train,val,test}.csv) and same metrics as
deer_classifier.py, so results are directly comparable.

Stage 1  probe     frozen backbone features (+ horizontal-flip average) and a
                   logistic-regression head; C and class weighting chosen on val
Stage 2  finetune  full fine-tune of one backbone; best epoch chosen on val

Usage:
  python deep_learning/vit_compare.py probe                       # all BACKBONES
  python deep_learning/vit_compare.py probe --backbones dinov2_b224 bioclip2
  python deep_learning/vit_compare.py finetune --backbone dinov2_b224 --task antler --seed 0
  python deep_learning/vit_compare.py export-ft                   # test predictions of fine-tunes
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from deer_classifier import (DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, SPLITS, TASKS,
                             official_csv)

# Labelled images to use: "crop" (bbox crops, default) or "full" (letterboxed
# whole frames), both from `deer_classifier.py build`. Set via --images.
IMAGE_VARIANT = "crop"

# Kaggle metric: macro F1 over the three valid age_antler combinations
COMP_CLASSES = ["ADULT_ANTLERED", "ADULT_ANTLERLESS", "YOUNG_ANTLERLESS"]

# name -> (library, model id, input resolution)
BACKBONES = {
    "dinov2_s224": ("timm", "vit_small_patch14_dinov2.lvd142m", 224),
    "dinov2_b224": ("timm", "vit_base_patch14_dinov2.lvd142m", 224),
    "dinov2_b448": ("timm", "vit_base_patch14_dinov2.lvd142m", 448),
    "dinov3_b224": ("timm", "vit_base_patch16_dinov3.lvd1689m", 224),
    "dinov3_b448": ("timm", "vit_base_patch16_dinov3.lvd1689m", 448),
    "dinov3_l224": ("timm", "vit_large_patch16_dinov3.lvd1689m", 224),
    "eva02_b448":  ("timm", "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", 448),
    "bioclip2":    ("open_clip", "hf-hub:imageomics/bioclip-2", 224),
}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def split_table(out_dir: Path, split: str) -> pd.DataFrame:
    if split == "official":  # unlabelled Kaggle test set
        df = pd.read_csv(official_csv(DEFAULT_DATA_DIR))
        img_dir = out_dir / "images_official_test" / "crop"
    else:
        df = pd.read_csv(out_dir / f"{split}.csv")
        img_dir = out_dir / "images" / IMAGE_VARIANT
    df["path"] = [str(img_dir / f) for f in df["filename"]]
    return df


def labels_for(df: pd.DataFrame, task: str) -> np.ndarray:
    if task == "comp":  # buck / doe / fawn as AGE_ANTLER strings
        return comp_labels(df)
    return df[TASKS[task][0]].str.lower().to_numpy()


def comp_metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score

    out = {"acc": round(accuracy_score(y_true, y_pred), 4),
           "comp_f1": round(comp_f1(y_true, y_pred), 4)}
    for task, i in (("age", 0), ("antler", 1)):
        out[f"{task}_bal_acc"] = round(balanced_accuracy_score(
            [v.split("_")[i] for v in y_true],
            [v.split("_")[i] for v in y_pred]), 4)
    return out


class ImageList(torch.utils.data.Dataset):
    def __init__(self, paths, transform, targets=None):
        self.paths, self.transform, self.targets = list(paths), transform, targets

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = self.transform(Image.open(self.paths[i]).convert("RGB"))
        return (x, self.targets[i]) if self.targets is not None else x


def build_backbone(name: str):
    """Return (backbone module mapping images -> feature vector, mean, std)."""
    lib, model_id, res = BACKBONES[name]
    if lib == "open_clip":
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(model_id)
        norm = [t for t in preprocess.transforms
                if t.__class__.__name__ == "Normalize"][0]
        return model.visual, list(norm.mean), list(norm.std), res
    import timm

    kwargs = {"num_classes": 0}
    if "eva02" not in model_id:
        kwargs["img_size"] = res
    model = timm.create_model(model_id, pretrained=True, **kwargs)
    cfg = model.pretrained_cfg
    return model, list(cfg["mean"]), list(cfg["std"]), res


def eval_transform(res, mean, std):
    from torchvision import transforms as T

    # crops are already letterboxed squares -> plain resize, no center crop
    return T.Compose([T.Resize((res, res), interpolation=T.InterpolationMode.BICUBIC),
                      T.ToTensor(), T.Normalize(mean, std)])


def train_transform(res, mean, std):
    from torchvision import transforms as T

    return T.Compose([
        T.RandomResizedCrop(res, scale=(0.6, 1.0), ratio=(0.8, 1.25),
                            interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.2, 0.02),
        T.ToTensor(), T.Normalize(mean, std)])


def metrics(y_true, y_pred, minority: str) -> dict:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 confusion_matrix, f1_score, recall_score)

    labels = sorted(set(y_true))
    return {
        "acc": round(accuracy_score(y_true, y_pred), 4),
        "bal_acc": round(balanced_accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "minority_recall": round(recall_score(y_true, y_pred, labels=[minority],
                                              average="macro"), 4),
        "confusion": json.dumps(confusion_matrix(y_true, y_pred,
                                                 labels=labels).tolist()),
    }


# --------------------------------------------------------------------------- #
# Stage 1: frozen features + logistic regression
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract(name: str, out_dir: Path, batch: int, workers: int,
            splits=SPLITS) -> dict:
    """Frozen features (mean of image + h-flip), cached per backbone/split."""
    cache = out_dir / "vit" / "features"
    cache.mkdir(parents=True, exist_ok=True)
    feats, model = {}, None
    for split in splits:
        tag = "" if IMAGE_VARIANT == "crop" or split == "official" else f"_{IMAGE_VARIANT}"
        f = cache / f"{name}{tag}_{split}.npy"
        if f.exists():
            feats[split] = np.load(f)
            continue
        if model is None:
            model, mean, std, res = build_backbone(name)
            model = model.cuda().eval()
            tf = eval_transform(res, mean, std)
        df = split_table(out_dir, split)
        dl = torch.utils.data.DataLoader(ImageList(df["path"], tf),
                                         batch_size=batch, num_workers=workers)
        out = []
        for x in dl:
            x = x.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                y = model(x).float() + model(torch.flip(x, dims=[3])).float()
            out.append((y / 2).cpu().numpy())
        feats[split] = np.concatenate(out)
        np.save(f, feats[split])
        print(f"  [{name}] {split}: features {feats[split].shape}")
    if model is not None:
        del model
        torch.cuda.empty_cache()
    return feats


def run_probe(out_dir: Path, names, batch: int, workers: int) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    results = out_dir / "experiments" / "vit_probe.csv"
    done = set(pd.read_csv(results)["backbone"]) if results.exists() else set()
    tables = {s: split_table(out_dir, s) for s in SPLITS}
    for name in names:
        if name in done:
            print(f"--- {name}: already in {results.name}, skipping")
            continue
        print(f"=== probe {name} {BACKBONES[name][1:]} ===")
        feats = extract(name, out_dir, batch, workers)
        scaler = StandardScaler().fit(feats["train"])
        X = {s: scaler.transform(f) for s, f in feats.items()}
        rows = []
        for task, (_, _, minority) in TASKS.items():
            y = {s: labels_for(tables[s], task) for s in SPLITS}
            best = None
            for C in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
                for cw in (None, "balanced"):
                    clf = LogisticRegression(C=C, class_weight=cw, max_iter=5000)
                    clf.fit(X["train"], y["train"])
                    m = metrics(y["val"], clf.predict(X["val"]), minority)
                    if best is None or m["bal_acc"] > best[0]["bal_acc"]:
                        best = (m, clf, C, cw)
            val_m, clf, C, cw = best
            test_m = metrics(y["test"], clf.predict(X["test"]), minority)
            row = {"backbone": name, "model_id": BACKBONES[name][1],
                   "res": BACKBONES[name][2], "task": task, "C": C,
                   "class_weight": cw or "none", "dim": X["train"].shape[1],
                   **{f"val_{k}": v for k, v in val_m.items()},
                   **{f"test_{k}": v for k, v in test_m.items()}}
            rows.append(row)
            print(f"--- {name} {task}: val bal_acc={val_m['bal_acc']:.4f} "
                  f"test bal_acc={test_m['bal_acc']:.4f} (C={C}, cw={cw})")
        results.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(results, mode="a", index=False,
                                  header=not results.exists())


# --------------------------------------------------------------------------- #
# Stage 1b: one 3-class head (buck / doe / fawn) scored by the Kaggle metric
# --------------------------------------------------------------------------- #
def comp_labels(df: pd.DataFrame) -> np.ndarray:
    return (df["age_status"].str.upper() + "_"
            + df["antler_status"].str.upper()).to_numpy()


def comp_f1(y_true, y_pred) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y_true, y_pred, labels=COMP_CLASSES,
                          average="macro", zero_division=0))


def stacked_features(spec: str, out_dir: Path, batch: int, workers: int,
                     splits) -> dict:
    """spec = 'a+b+...': concatenate several backbones' features."""
    parts = [extract(n, out_dir, batch, workers, splits)
             for n in spec.split("+")]
    return {s: np.concatenate([p[s] for p in parts], axis=1) for s in splits}


def make_probe(C, cw):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, class_weight=cw, max_iter=5000))


def spec_id(spec: str) -> str:
    return spec if IMAGE_VARIANT == "crop" else f"{spec}@{IMAGE_VARIANT}"


def run_probe3(out_dir: Path, specs, batch: int, workers: int) -> None:
    from sklearn.metrics import balanced_accuracy_score

    results = out_dir / "experiments" / "vit_probe3.csv"
    done = set(pd.read_csv(results)["spec"]) if results.exists() else set()
    tables = {s: split_table(out_dir, s) for s in SPLITS}
    y = {s: comp_labels(t) for s, t in tables.items()}
    for spec in specs:
        if spec_id(spec) in done:
            print(f"--- {spec}: already in {results.name}, skipping")
            continue
        X = stacked_features(spec, out_dir, batch, workers, SPLITS)
        best = None
        for C in (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1):
            for cw in (None, "balanced"):
                clf = make_probe(C, cw).fit(X["train"], y["train"])
                f1 = comp_f1(y["val"], clf.predict(X["val"]))
                if best is None or f1 > best[0]:
                    best = (f1, clf, C, cw)
        val_f1, clf, C, cw = best
        pred = clf.predict(X["test"])
        row = {"spec": spec_id(spec), "dim": X["train"].shape[1], "C": C,
               "class_weight": cw or "none", "val_comp_f1": round(val_f1, 4),
               "test_comp_f1": round(comp_f1(y["test"], pred), 4)}
        for task, idx in (("age", 0), ("antler", 1)):
            t = [v.split("_")[idx] for v in y["test"]]
            p = [v.split("_")[idx] for v in pred]
            row[f"test_{task}_bal_acc"] = round(balanced_accuracy_score(t, p), 4)
        print(f"--- {spec}: val F1={val_f1:.4f} test F1={row['test_comp_f1']:.4f}"
              f" (C={C}, cw={cw})")
        pd.DataFrame([row]).to_csv(results, mode="a", index=False,
                                   header=not results.exists())


def run_submit(out_dir: Path, spec: str, batch: int, workers: int) -> None:
    """Refit the chosen 3-class probe on ALL labelled data; predict official."""
    import time

    best = pd.read_csv(out_dir / "experiments" / "vit_probe3.csv")
    row = best[best["spec"] == spec].iloc[0]
    cw = None if row["class_weight"] == "none" else row["class_weight"]
    X = stacked_features(spec, out_dir, batch, workers, SPLITS)
    y = np.concatenate([comp_labels(split_table(out_dir, s)) for s in SPLITS])
    clf = make_probe(float(row["C"]), cw).fit(
        np.concatenate([X[s] for s in SPLITS]), y)

    t0 = time.time()
    Xo = stacked_features(spec, out_dir, batch, workers, ["official"])["official"]
    pred = clf.predict(Xo)
    official = split_table(out_dir, "official")
    sub = pd.DataFrame({"filename": official["filename"],
                        "antler_status": [p.split("_", 1)[1] for p in pred],
                        "age_status": [p.split("_", 1)[0] for p in pred]})
    path = out_dir / f"submission_vit_{spec.replace('+', '-')}.csv"
    sub.to_csv(path, index=False)
    print(f"Wrote {path} ({time.time() - t0:.1f}s incl. any feature extraction)")
    print(pd.Series(pred).value_counts().to_string())


# --------------------------------------------------------------------------- #
# Stage 2: full fine-tune
# --------------------------------------------------------------------------- #
class Classifier(torch.nn.Module):
    def __init__(self, backbone, dim, n_classes):
        super().__init__()
        self.backbone = backbone
        self.head = torch.nn.Linear(dim, n_classes)

    def forward(self, x):
        return self.head(self.backbone(x))


def run_finetune(out_dir: Path, name: str, task: str, epochs: int, lr: float,
                 batch: int, workers: int, seed: int, res: int | None) -> None:
    import math

    torch.manual_seed(seed)
    np.random.seed(seed)
    tag = f"{task}_{name}{'_r' + str(res) if res else ''}_s{seed}"
    results = out_dir / "experiments" / "vit_finetune.csv"
    if results.exists() and (pd.read_csv(results)["run"] == tag).any():
        print(f"--- {tag}: already in {results.name}, skipping")
        return
    if res:  # override input resolution
        lib, mid, _ = BACKBONES[name]
        BACKBONES[name] = (lib, mid, res)
    backbone, mean, std, res = build_backbone(name)
    if hasattr(backbone, "set_grad_checkpointing"):
        backbone.set_grad_checkpointing(True)
    tables = {s: split_table(out_dir, s) for s in SPLITS}
    classes = sorted(set(labels_for(tables["train"], task)))
    if task == "comp":
        score, key = comp_metrics, "comp_f1"
    else:
        score, key = (lambda t, p: metrics(t, p, TASKS[task][2])), "bal_acc"
    with torch.no_grad():
        dim = backbone(torch.zeros(1, 3, res, res)).shape[-1]
    model = Classifier(backbone, dim, len(classes)).cuda()

    def loader(split, train):
        y = [classes.index(c) for c in labels_for(tables[split], task)]
        tf = (train_transform if train else eval_transform)(res, mean, std)
        return torch.utils.data.DataLoader(
            ImageList(tables[split]["path"], tf, y), batch_size=batch,
            shuffle=train, num_workers=workers, drop_last=train,
            persistent_workers=True)

    dl_train, dl_val, dl_test = loader("train", True), loader("val", False), \
        loader("test", False)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": lr},
        {"params": model.head.parameters(), "lr": lr * 10},
    ], weight_decay=0.05)
    total = epochs * len(dl_train)
    warmup = len(dl_train)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (
        s / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup)
                                 / max(1, total - warmup)))))
    scaler = torch.amp.GradScaler()

    @torch.no_grad()
    def predict(dl):
        model.eval()
        preds = []
        for x, _ in dl:
            x = x.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                p = model(x).softmax(1) + model(torch.flip(x, dims=[3])).softmax(1)
            preds.extend(classes[i] for i in p.argmax(1).tolist())
        return preds

    ckpt = out_dir / "vit" / "checkpoints" / f"{tag}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    best_bal, best_epoch, log = -1, 0, []
    y_val = list(labels_for(tables["val"], task))
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for x, y in dl_train:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        m = score(y_val, predict(dl_val))
        log.append({"epoch": epoch, "loss": running / len(dl_train), **m})
        print(f"  [{tag}] epoch {epoch:2d} loss={running / len(dl_train):.4f} "
              f"val {key}={m[key]:.4f}", flush=True)
        if m[key] > best_bal:
            best_bal, best_epoch = m[key], epoch
            torch.save(model.state_dict(), ckpt)
    pd.DataFrame(log).to_csv(ckpt.with_suffix(".log.csv"), index=False)

    model.load_state_dict(torch.load(ckpt))
    val_m = score(y_val, predict(dl_val))
    test_m = score(list(labels_for(tables["test"], task)), predict(dl_test))
    row = {"run": tag, "backbone": name, "task": task, "res": res,
           "seed": seed, "epochs": epochs, "lr": lr, "batch": batch,
           "best_epoch": best_epoch,
           **{f"val_{k}": v for k, v in val_m.items()},
           **{f"test_{k}": v for k, v in test_m.items()}}
    print(f"--- {tag}: best epoch {best_epoch} val {key}={val_m[key]:.4f} "
          f"test {key}={test_m[key]:.4f}")
    pd.DataFrame([row]).to_csv(results, mode="a", index=False,
                               header=not results.exists())


def load_finetuned(out_dir: Path, tag: str):
    """Rebuild a fine-tuned 3-class model from its checkpoint (task "comp")."""
    task, rest = tag.split("_", 1)
    name = rest.rsplit("_s", 1)[0]
    backbone, mean, std, res = build_backbone(name)
    with torch.no_grad():
        dim = backbone(torch.zeros(1, 3, res, res)).shape[-1]
    classes = sorted(set(labels_for(split_table(out_dir, "train"), task)))
    model = Classifier(backbone, dim, len(classes))
    model.load_state_dict(torch.load(out_dir / "vit" / "checkpoints" / f"{tag}.pt",
                                     map_location="cpu"))
    return model.eval(), eval_transform(res, mean, std), classes


def run_export_ft(out_dir: Path, batch: int, workers: int) -> None:
    """Per-image test predictions of every saved 3-class fine-tune (same
    flip-averaged inference as run_finetune), checked against the logged F1."""
    log = pd.read_csv(out_dir / "experiments" / "vit_finetune.csv").set_index("run")
    test = split_table(out_dir, "test")
    for ckpt in sorted((out_dir / "vit" / "checkpoints").glob("comp_*_s*.pt")):
        tag = ckpt.stem
        path = out_dir / "predictions" / f"vit_ft_{tag[len('comp_'):]}__test.csv"
        if path.exists() or tag not in log.index:
            continue
        model, tf, classes = load_finetuned(out_dir, tag)
        model = model.cuda()
        dl = torch.utils.data.DataLoader(ImageList(test["path"], tf), batch_size=batch,
                                         num_workers=workers)
        preds = []
        with torch.no_grad():
            for x in dl:
                x = x.cuda(non_blocking=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    pr = model(x).softmax(1) + model(torch.flip(x, dims=[3])).softmax(1)
                preds.extend(classes[i] for i in pr.argmax(1).tolist())
        f1 = comp_f1(comp_labels(test), preds)
        print(f"{tag}: test comp F1 {f1:.4f} (logged {log.loc[tag, 'test_comp_f1']:.4f})",
              flush=True)
        pd.DataFrame({"filename": test.filename, "pred": preds}).to_csv(path, index=False)
        del model
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["probe", "probe3", "submit", "finetune",
                                      "export-ft"])
    p.add_argument("--specs", nargs="+", default=None,
                   help="probe3: backbones or a+b feature stacks")
    p.add_argument("--spec", default=None, help="submit: probe3 spec to use")
    p.add_argument("--images", choices=["crop", "full"], default="crop",
                   help="labelled image variant (probe/probe3)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    p.add_argument("--backbone", default="dinov2_b224")
    p.add_argument("--task", choices=list(TASKS) + ["comp"], default="comp")
    p.add_argument("--res", type=int, default=None, help="finetune resolution")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.step == "probe":
        run_probe(args.out_dir, args.backbones, args.batch, args.workers)
    elif args.step == "probe3":
        global IMAGE_VARIANT
        IMAGE_VARIANT = args.images
        run_probe3(args.out_dir, args.specs or list(BACKBONES), args.batch,
                   args.workers)
    elif args.step == "export-ft":
        run_export_ft(args.out_dir, args.batch, args.workers)
    elif args.step == "submit":
        run_submit(args.out_dir, args.spec, args.batch, args.workers)
    else:
        run_finetune(args.out_dir, args.backbone, args.task, args.epochs,
                     args.lr, args.batch, args.workers, args.seed, args.res)


if __name__ == "__main__":
    main()
