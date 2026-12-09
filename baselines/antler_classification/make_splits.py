"""make_splits.py - run once to make splits: python make_splits.py --data-dir data"""
import argparse
from pathlib import Path
 
from load_labels import load_labels
from splits import make_splits, check_splits, save_splits
 
ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
 
df = load_labels(args.data_dir)
train, val, test = make_splits(df, seed=args.seed)
check_splits(train, val, test)
save_splits(train, val, test, Path(args.data_dir) / "splits")
print("saved to", Path(args.data_dir) / "splits")