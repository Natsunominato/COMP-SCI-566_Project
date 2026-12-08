"""load_labels.py - read Snapshot_WI-Oh_Deer_data-v2.csv and Snapshot_WI-Oh_Deer_locs-v2.csv.
    
    return one clean table (one row per image)."""
from pathlib import Path
 
import pandas as pd
 
DATA_CSV = "Snapshot_WI-Oh_Deer_data-v2.csv"
LOCS_CSV = "Snapshot_WI-Oh_Deer_locs-v2.csv"
 
 
def load_labels(data_dir):
    data_dir = Path(data_dir)
    df = pd.read_csv(data_dir / DATA_CSV)
    locs = pd.read_csv(data_dir / LOCS_CSV)
    df = df.merge(locs, on="camera_location_seq_no", how="left")
 
    # binary targets
    df["antler"] = (df.antler_status == "ANTLERED").astype(int)
    df["adult"] = (df.age_status == "ADULT").astype(int)
 
    # boxes are normalized [0,1]: top-left origin + width/height -> corners
    df["x0"] = df.bbox_origin_x
    df["y0"] = df.bbox_origin_y
    df["x1"] = (df.bbox_origin_x + df.bbox_width).clip(upper=1.0)
    df["y1"] = (df.bbox_origin_y + df.bbox_height).clip(upper=1.0)
    df["box_area"] = df.bbox_width * df.bbox_height  # for small-deer error analysis
    return df
 