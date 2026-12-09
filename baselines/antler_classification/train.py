"""train.py - baseline antler (or adult) classifier: pretrained ResNet fine-tuned on deer images.

Example:
    python train.py --data-dir data --img-dir data/images --mode gt_crop --target antler
    python train.py --data-dir data --img-dir data/images --mode full    --target antler
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from torch.utils.data import DataLoader
from torchvision import models, transforms as T

from dataset import DeerDataset


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--img-dir", default="data/images")
    ap.add_argument("--mode", default="gt_crop", choices=["full", "gt_crop"])
    ap.add_argument("--target", default="antler", choices=["antler", "adult"])
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=4) 
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="runs")
    return ap.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_name = f"{args.arch}_{args.mode}_{args.target}"
    out = Path(args.out_dir) / run_name
    out.mkdir(parents=True, exist_ok=True)

    # load data
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) 
    train_tf = T.Compose([T.Resize((args.size, args.size)), T.RandomHorizontalFlip(),
                          T.ColorJitter(0.3, 0.3, 0.2), T.ToTensor(), norm])
    eval_tf = T.Compose([T.Resize((args.size, args.size)), T.ToTensor(), norm])

    splits = {s: pd.read_csv(Path(args.data_dir) / "splits" / f"{s}.csv") for s in ["train", "val", "test"]}

    def make_loader(split, tf, shuffle):
        ds = DeerDataset(splits[split], args.img_dir, mode=args.mode, target=args.target, transform=tf)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
                          pin_memory=(dev == "cuda"), persistent_workers=(args.workers > 0))

    train_dl = make_loader("train", train_tf, True)
    val_dl = make_loader("val", eval_tf, False)
    test_dl = make_loader("test", eval_tf, False)

    # Model. Default to resnet18 for speed
    if args.arch == "resnet18":
        model = models.resnet18(weights="IMAGENET1K_V1")
    else:
        model = models.resnet50(weights="IMAGENET1K_V2")
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.to(dev)

    pos_rate = splits["train"][args.target].mean()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos_rate) / pos_rate, device=dev, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    @torch.no_grad()
    def predict(dl):
        model.eval()
        probs, ys = [], []
        for x, y in dl:
            probs += torch.sigmoid(model(x.to(dev)).squeeze(1)).cpu().tolist()
            ys += y.tolist()
        return np.array(probs), np.array(ys)

    def best_threshold(probs, ys):
        ts = np.linspace(0.05, 0.95, 19)
        f1s = [f1_score(ys, probs > t, zero_division=0) for t in ts]
        return float(ts[int(np.argmax(f1s))]), float(max(f1s))

    def metrics(probs, ys, t):
        pred = probs > t
        return {"f1": f1_score(ys, pred, zero_division=0), "precision": precision_score(ys, pred, zero_division=0),
                "recall": recall_score(ys, pred, zero_division=0), "accuracy": accuracy_score(ys, pred)}

    # Train model, save best checkpoint based on validation F1
    best_f1, best_t = -1, 0.5
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x).squeeze(1), y)
            loss.backward(); opt.step()
            total += loss.item() * len(x)
        sched.step()
        probs, ys = predict(val_dl)
        t, f1 = best_threshold(probs, ys)
        print(f"epoch {epoch+1}/{args.epochs}  train_loss={total/len(train_dl.dataset):.4f}  val_F1={f1:.4f} (thr={t:.2f})")
        if f1 > best_f1:
            best_f1, best_t = f1, t
            torch.save(model.state_dict(), out / "best.pt")

    # Evaluate best model on validation and test sets
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    vp, vy = predict(val_dl)
    tp, ty = predict(test_dl)
    results = {"run": run_name, "threshold": best_t, "val": metrics(vp, vy, best_t),
               "test": metrics(tp, ty, best_t), "args": vars(args)}
    json.dump(results, open(out / "results.json", "w"), indent=2)
    pd.DataFrame({"filename": splits["test"].filename, "prob": tp, "label": ty}).to_csv(out / "test_preds.csv", index=False)
    print(json.dumps({k: results[k] for k in ["run", "threshold", "val", "test"]}, indent=2))


if __name__ == "__main__":
    main()