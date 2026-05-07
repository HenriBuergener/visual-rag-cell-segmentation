"""
update_tiling_wilcoxon.py
=========================
Recomputes per-image metrics for the doubly-filtered Tiling masks
(SAM3_Tiling_Filtered_Final/) and updates results_image_level.csv.
Then re-runs Wilcoxon signed-rank tests for all Tiling-related pairs.

Run: venv/bin/python update_tiling_wilcoxon.py
"""

import os
import warnings
import itertools

import numpy as np
import pandas as pd
import cv2
import tifffile
from scipy import stats
from stardist.matching import matching
from skimage.measure import label as sklabel
from tqdm import tqdm

# Override the data root via the MASTERARBEIT_DATA_DIR environment variable.
BASE = os.environ.get("MASTERARBEIT_DATA_DIR", os.getcwd())
FILTERED_DIR = os.path.join(BASE, "SAM3_Tiling_Filtered_Final")
GT_DIR = os.path.join(BASE, "CellBinDB")
CSV_PATH = os.path.join(BASE, "Final_Thesis_Evaluation_Extended_mAP", "results_image_level.csv")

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


def compute_metrics(gt, pred):
    stats_50 = matching(gt, pred, thresh=0.5)
    aps = []
    for t in MAP_THRESHOLDS:
        s = matching(gt, pred, thresh=t)
        aps.append(s.accuracy)
    mean_ap = np.mean(aps)
    return {
        "mAP": mean_ap,
        "CSI_50": stats_50.accuracy,
        "PQ": stats_50.panoptic_quality,
        "Recall": stats_50.recall,
        "Precision": stats_50.precision,
        "n_pred": stats_50.n_pred,
        "n_true": stats_50.n_true,
    }


def main():
    gt_map = get_gt_map(GT_DIR)
    print(f"Ground truth images: {len(gt_map)}")

    # Load existing CSV
    df = pd.read_csv(CSV_PATH)
    print(f"CSV loaded: {len(df)} rows, methods: {df['Method'].unique().tolist()}")

    # Get existing Tiling rows for inference time
    tiling_rows = df[df["Method"] == "Tiling (Ours)"].set_index("Image")

    # Compute new metrics
    new_rows = []
    for img_id, gt_path in tqdm(sorted(gt_map.items()), desc="Computing Tiling metrics"):
        pred_path = find_pred(img_id, FILTERED_DIR)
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

        metrics = compute_metrics(gt, pred)

        # Get inference time from existing data
        inf_time = tiling_rows.loc[img_id, "Inference Time (s)"] if img_id in tiling_rows.index else 2.46

        new_rows.append({
            "Method": "Tiling (Ours)",
            "Image": img_id,
            "Inference Time (s)": inf_time,
            "mAP": metrics["mAP"],
            "CSI_50": metrics["CSI_50"],
            "PQ": metrics["PQ"],
            "Recall": metrics["Recall"],
            "Precision": metrics["Precision"],
            "GT_Count": metrics["n_true"],
            "Pred_Count": metrics["n_pred"],
            "Detected": metrics["n_pred"] > 0,
        })

    new_tiling_df = pd.DataFrame(new_rows)
    print(f"\nNew Tiling rows: {len(new_tiling_df)}")
    print(f"  mAP:       {new_tiling_df['mAP'].mean():.3f} ± {new_tiling_df['mAP'].std():.3f}")
    print(f"  PQ:        {new_tiling_df['PQ'].mean():.3f} ± {new_tiling_df['PQ'].std():.3f}")
    print(f"  Precision: {new_tiling_df['Precision'].mean():.3f}")
    print(f"  Recall:    {new_tiling_df['Recall'].mean():.3f}")

    # Replace Tiling rows in CSV
    df_no_tiling = df[df["Method"] != "Tiling (Ours)"]
    df_updated = pd.concat([df_no_tiling, new_tiling_df], ignore_index=True)
    df_updated.to_csv(CSV_PATH, index=False)
    print(f"\nCSV updated: {CSV_PATH}")

    # Re-run Wilcoxon for Tiling-related pairs
    print("\n=== Wilcoxon Signed-Rank Tests (Tiling-related) ===")
    tiling_pairs = [
        ("RAG (Rank 2 - Standard)", "Tiling (Ours)"),
        ("Text (Baseline)", "Tiling (Ours)"),
    ]

    for metric in ["mAP", "PQ"]:
        for m1, m2 in tiling_pairs:
            g1 = df_updated[df_updated["Method"] == m1][["Image", metric]].set_index("Image")[metric]
            g2 = df_updated[df_updated["Method"] == m2][["Image", metric]].set_index("Image")[metric]
            common = g1.index.intersection(g2.index)
            a = g1.loc[common].values
            b = g2.loc[common].values
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stat, p = stats.wilcoxon(a, b, alternative="two-sided")
            print(f"  {metric:>4s} | {m1} vs {m2}: W={stat:,.0f}, p={p:.2e}, sig={p<0.05}")


if __name__ == "__main__":
    main()
