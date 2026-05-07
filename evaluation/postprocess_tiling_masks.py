"""
postprocess_tiling_masks.py
===========================
Post-processes Tiling prediction masks to remove small fragment artifacts
caused by tile-boundary stitching. Evaluates multiple minimum-size thresholds
and reports metrics (mAP, PQ, CSI_50, FP/TP ratio) for each.

Run: venv/bin/python postprocess_tiling_masks.py
"""

import os
import numpy as np
import cv2
import tifffile
from stardist.matching import matching
from tqdm import tqdm
from skimage.measure import label as sklabel

# Override the data root via the MASTERARBEIT_DATA_DIR environment variable.
BASE = os.environ.get("MASTERARBEIT_DATA_DIR", os.getcwd())
TILING_DIR = os.path.join(BASE, "SAM3_Tiling_Batch_Results")
GT_DIR = os.path.join(BASE, "CellBinDB")
OUTPUT_DIR_TEMPLATE = os.path.join(BASE, "SAM3_Tiling_Filtered_{}")

# Minimum size thresholds to evaluate (in pixels)
MIN_SIZE_THRESHOLDS = [0, 25, 50, 75, 100, 150]

# mAP IoU thresholds
MAP_THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]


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
    for suffix in ["-img_pred_labels.tif", "_pred_labels.tif",
                   "-img_pred_labels.tiff", "_pred_labels.tiff"]:
        p = os.path.join(pred_dir, img_id + suffix)
        if os.path.exists(p):
            return p
    return None


def filter_small_instances(mask, min_size):
    """Remove instances smaller than min_size pixels."""
    if min_size <= 0:
        return mask
    filtered = mask.copy()
    for uid in np.unique(filtered):
        if uid == 0:
            continue
        if np.sum(filtered == uid) < min_size:
            filtered[filtered == uid] = 0
    return filtered


def compute_metrics(gt, pred):
    """Compute mAP, PQ, CSI_50, and instance counts."""
    stats_50 = matching(gt, pred, thresh=0.5)

    aps = []
    for t in MAP_THRESHOLDS:
        s = matching(gt, pred, thresh=t)
        aps.append(s.accuracy)
    mean_ap = np.mean(aps)

    return {
        "mAP": mean_ap,
        "PQ": stats_50.panoptic_quality,
        "CSI_50": stats_50.accuracy,
        "Precision": stats_50.precision,
        "Recall": stats_50.recall,
        "TP": stats_50.tp,
        "FP": stats_50.fp,
        "FN": stats_50.fn,
        "n_pred": stats_50.n_pred,
        "n_true": stats_50.n_true,
    }


def main():
    gt_map = get_gt_map(GT_DIR)
    print(f"Ground truth images: {len(gt_map)}")

    # Collect results per threshold
    results = {t: [] for t in MIN_SIZE_THRESHOLDS}

    for img_id, gt_path in tqdm(sorted(gt_map.items()), desc="Processing"):
        pred_path = find_pred(img_id, TILING_DIR)
        gt = cv2.imread(gt_path, -1)
        if gt is None:
            continue
        if np.max(gt) == 1 or len(np.unique(gt)) <= 2:
            gt = sklabel(gt > 0)

        if pred_path:
            pred = tifffile.imread(pred_path)
            if pred.shape != gt.shape:
                pred = cv2.resize(pred.astype(np.uint16),
                                  (gt.shape[1], gt.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
        else:
            pred = np.zeros_like(gt)

        for min_size in MIN_SIZE_THRESHOLDS:
            filtered = filter_small_instances(pred, min_size)
            # Relabel to ensure contiguous IDs
            if min_size > 0:
                filtered = sklabel(filtered > 0).astype(np.int32)
                # Preserve original instance boundaries
                filtered = np.where(filtered > 0, pred * (filtered > 0), 0)
                # Actually just re-use the filtered mask directly
                filtered = filter_small_instances(pred, min_size)

            metrics = compute_metrics(gt, filtered)
            results[min_size].append(metrics)

    # Print summary
    print(f"\n{'='*90}")
    print(f"{'Min Size':>10} | {'mAP':>8} | {'PQ':>8} | {'CSI_50':>8} | "
          f"{'Prec':>8} | {'Recall':>8} | {'FP/TP':>8} | {'Pred/Img':>10}")
    print(f"{'-'*90}")

    for min_size in MIN_SIZE_THRESHOLDS:
        data = results[min_size]
        n = len(data)
        mAP = np.mean([d["mAP"] for d in data])
        pq = np.mean([d["PQ"] for d in data])
        csi = np.mean([d["CSI_50"] for d in data])
        prec = np.mean([d["Precision"] for d in data])
        rec = np.mean([d["Recall"] for d in data])
        total_tp = sum(d["TP"] for d in data)
        total_fp = sum(d["FP"] for d in data)
        total_pred = sum(d["n_pred"] for d in data)
        fp_tp = total_fp / total_tp if total_tp > 0 else float("inf")

        label = "ORIGINAL" if min_size == 0 else f">={min_size}px"
        print(f"{label:>10} | {mAP:>8.3f} | {pq:>8.3f} | {csi:>8.3f} | "
              f"{prec:>8.3f} | {rec:>8.3f} | {fp_tp:>8.3f} | {total_pred/n:>10.1f}")

    print(f"{'='*90}")


if __name__ == "__main__":
    main()
