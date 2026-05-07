"""
compute_pixel_dice.py
=====================
Computes pixel-level binary Dice coefficient for all methods.
Formula: 2 * |GT ∩ Pred| / (|GT| + |Pred|)

Run: venv/bin/python compute_pixel_dice.py
"""

import os
import cv2
import numpy as np
import tifffile
from tqdm import tqdm

# Override the data root via the MASTERARBEIT_DATA_DIR environment variable.
# The directory is expected to contain CellBinDB/ and the SAM3_*/Cellpose_*/StarDist_* result folders.
BASE = os.environ.get("MASTERARBEIT_DATA_DIR", os.getcwd())
GT_DIR = os.path.join(BASE, "CellBinDB")

FOLDERS = {
    "Text (Baseline)":                    "SAM3_Text_Results",
    "RAG (Rank 1000 - Negative Control)": "SAM3_RAG_Results_RANK1000",
    "RAG (Rank 2 - Standard)":            "SAM3_RAG_Results",
    "RAG (Rank 1 - Oracle)":              "SAM3_RAG_Results_RANK1",
    "Tiling (Ours)":                      "SAM3_Tiling_Batch_Results",
    "StarDist (Upper Bound)":             "StarDist_Optimization_Results",
    "Cellpose (Upper Bound)":             "Cellpose_Optimization_Results",
}


def calculate_pixel_dice(gt_mask, pred_mask):
    if gt_mask.shape != pred_mask.shape:
        pred_mask = cv2.resize(
            pred_mask.astype(np.uint16),
            (gt_mask.shape[1], gt_mask.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    gt_bin = (gt_mask > 0).astype(bool)
    pred_bin = (pred_mask > 0).astype(bool)
    intersection = np.logical_and(gt_bin, pred_bin).sum()
    total = gt_bin.sum() + pred_bin.sum()
    if total == 0:
        return 1.0
    return 2.0 * intersection / total


def get_gt_map(gt_dir):
    gt_map = {}
    for dirpath, _, filenames in os.walk(gt_dir):
        for f in filenames:
            if f.endswith("-instancemask.tif"):
                img_id = f.replace("-instancemask.tif", "")
                gt_map[img_id] = os.path.join(dirpath, f)
            elif f.endswith("-mask.tif"):
                img_id = f.replace("-mask.tif", "")
                if img_id not in gt_map:
                    gt_map[img_id] = os.path.join(dirpath, f)
    return gt_map


def find_pred(img_id, pred_dir):
    """Find prediction mask for a given image ID."""
    candidates = [
        f"{img_id}-img_pred_labels.tif",    # SAM3 format
        f"{img_id}_pred_labels.tif",         # Cellpose/StarDist format
        f"{img_id}-img_pred_labels.tiff",
        f"{img_id}_pred_labels.tiff",
    ]
    for c in candidates:
        p = os.path.join(pred_dir, c)
        if os.path.exists(p):
            return p
    return None


def main():
    gt_map = get_gt_map(GT_DIR)
    print(f"Ground truth images: {len(gt_map)}")

    print(f"\n{'Method':<42} {'Mean Dice':>10} {'Std':>10} {'N':>6}")
    print("-" * 72)

    for method, folder in FOLDERS.items():
        pred_dir = os.path.join(BASE, folder)
        if not os.path.isdir(pred_dir):
            print(f"{method:<42} MISSING DIRECTORY")
            continue

        dices = []
        for img_id, gt_path in tqdm(gt_map.items(), desc=method[:30], leave=False):
            pred_path = find_pred(img_id, pred_dir)
            gt = cv2.imread(gt_path, -1)
            if gt is None:
                continue

            if pred_path and os.path.exists(pred_path):
                pred = tifffile.imread(pred_path)
            else:
                # No prediction = empty mask
                pred = np.zeros_like(gt)

            dices.append(calculate_pixel_dice(gt, pred))

        if dices:
            arr = np.array(dices)
            print(f"{method:<42} {arr.mean():>10.3f} {arr.std():>10.3f} {len(arr):>6}")
        else:
            print(f"{method:<42} NO DATA")


if __name__ == "__main__":
    main()
