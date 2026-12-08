
"""splits.py - train/val/test splits for antler detection. Uses fixed, stratified image-level split (seed 42).

    3,415 training, 732 validation, 732 test images
"""
import json
from pathlib import Path
 
from PIL import Image
from sklearn.model_selection import train_test_split
 
SEED, VAL_N, TEST_N = 42, 732, 732
 
 
def find_unreadable(df, img_dir):
    """Filenames that cannot be fully decoded (e.g. truncated JPEGs)."""
    img_dir, bad = Path(img_dir), []
    for i, f in enumerate(df.filename, 1):
        path = img_dir / f
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - check --img-dir")
        try:
            with Image.open(path) as im:
                im.load()
        except Exception as e:
            bad.append(f)
            print(f"unreadable: {f} ({type(e).__name__}: {e})")
        if i % 1000 == 0:
            print(f"  checked {i}/{len(df)} images")
    return bad
 
 
def make_splits(df, seed=SEED, val_n=VAL_N, test_n=TEST_N):
    strat = df.age_status.astype(str) + "_" + df.antler_status.astype(str)
    rest, test = train_test_split(df, test_size=test_n, stratify=strat, random_state=seed)
    train, val = train_test_split(rest, test_size=val_n, stratify=strat.loc[rest.index], random_state=seed)
    return train, val, test
 
 
def check_splits(train, val, test):
    for name, s in [("train", train), ("val", val), ("test", test)]:
        print(f"{name:5s} n={len(s):5d} antlered={s.antler.mean():.3f} adult={s.adult.mean():.3f}")
    names = [set(s.filename) for s in (train, val, test)]
    assert not (names[0] & names[1] or names[0] & names[2] or names[1] & names[2]), "same image in two splits!"
 
 
def save_splits(train, val, test, out_dir, info=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if info is not None:  # records how these files were made, so stale splits are never reused by mistake
        json.dump(info, open(out / "split_info.json", "w"), indent=2)
    for name, s in [("train", train), ("val", val), ("test", test)]:
        s.to_csv(out / f"{name}.csv", index=False)