#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Post-hoc score-threshold filtering for SAM 3 tiling results.

Loads ``_pred_labels.tif`` + ``_meta.json`` from the tiling output directory,
filters instances below each confidence threshold, writes filtered masks to
new directories, and produces a per-threshold summary CSV with mAP / PQ /
Recall / Precision computed against the ground-truth masks.

Run:
    python -m pipeline.post_hoc_filter --input-dir SAM3_Tiling_Batch_Results \\
        --gt-dir CellBinDB --output-csv tiling_filter_results.csv
"""

import argparse
import os
import json
import numpy as np
import pandas as pd
import tifffile
import cv2
from stardist.matching import matching


def get_all_ground_truth_ids(gt_root_dir):
    gt_map = {}
    for dirpath, _, filenames in os.walk(gt_root_dir):
        for f in filenames:
            if f.endswith("-instancemask.tif"):
                img_id = f.replace("-instancemask.tif", "")
                gt_map[img_id] = os.path.join(dirpath, f)
            elif f.endswith("-mask.tif"):
                img_id = f.replace("-mask.tif", "")
                if img_id not in gt_map:
                    gt_map[img_id] = os.path.join(dirpath, f)
    return gt_map


def filter_label_mask(pred_labels, instance_scores, threshold):
    filtered = pred_labels.copy()
    for inst_id, score in instance_scores.items():
        if score < threshold:
            filtered[filtered == int(inst_id)] = 0
    return filtered.astype(np.uint16)


def load_gt(gt_path):
    gt = cv2.imread(gt_path, -1)
    if gt is None:
        return None
    if np.max(gt) == 1 or len(np.unique(gt)) <= 2:
        from skimage.measure import label
        gt = label(gt > 0)
    return gt


def compute_metrics(gt, pred_labels):
    n_true = len(np.unique(gt)) - 1 if np.max(gt) > 0 else 0

    if pred_labels is None or np.max(pred_labels) == 0:
        return {
            "mAP": 0.0, "CSI_50": 0.0, "PQ": 0.0,
            "Recall": 0.0, "Precision": 0.0,
            "GT_Count": n_true, "Pred_Count": 0,
        }

    pred = pred_labels
    if pred.shape != gt.shape:
        pred = cv2.resize(pred.astype(np.uint16),
                          (gt.shape[1], gt.shape[0]),
                          interpolation=cv2.INTER_NEAREST)

    iou_thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
    aps = []
    stats_50 = matching(gt, pred, thresh=0.5)
    for t in iou_thresholds:
        s = matching(gt, pred, thresh=t)
        aps.append(s.accuracy)

    return {
        "mAP": float(np.mean(aps)),
        "CSI_50": float(stats_50.accuracy),
        "PQ": float(stats_50.panoptic_quality),
        "Recall": float(stats_50.recall),
        "Precision": float(stats_50.precision),
        "GT_Count": int(stats_50.n_true),
        "Pred_Count": int(stats_50.n_pred),
    }


def count_instances(label_mask):
    return int(len(np.unique(label_mask)) - 1)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", default="SAM3_Tiling_Batch_Results",
                   help="Directory containing _pred_labels.tif + _meta.json files.")
    p.add_argument("--gt-dir", default="CellBinDB",
                   help="Ground-truth dataset root.")
    p.add_argument("--output-csv", default="tiling_filter_results.csv")
    p.add_argument("--thresholds", type=float, nargs="+",
                   default=[0.25, 0.30, 0.35, 0.40, 0.45, 0.50])
    p.add_argument("--output-root", default=".",
                   help="Where to create the per-threshold filtered directories.")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"Input:  {args.input_dir}")
    print(f"GT dir: {args.gt_dir}")

    meta_files = sorted([f for f in os.listdir(args.input_dir) if f.endswith("_meta.json")])
    print(f"Found {len(meta_files)} result files in {args.input_dir}")

    print("Indexing ground truth...")
    gt_map = get_all_ground_truth_ids(args.gt_dir)
    print(f"Ground truth images indexed: {len(gt_map)}")

    output_dirs = {}
    for thresh in args.thresholds:
        out_dir = os.path.join(args.output_root, f"SAM3_Tiling_Filtered_{thresh:.2f}")
        os.makedirs(out_dir, exist_ok=True)
        output_dirs[thresh] = out_dir

    all_rows = []
    skipped = 0

    for meta_fname in meta_files:
        base = meta_fname.replace("_meta.json", "")
        pred_fname = base + "_pred_labels.tif"

        meta_path = os.path.join(args.input_dir, meta_fname)
        pred_path = os.path.join(args.input_dir, pred_fname)

        if not os.path.exists(pred_path):
            skipped += 1
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        instance_scores = meta.get("instance_scores", {})
        instance_scores_int = {int(k): float(v) for k, v in instance_scores.items()}

        pred_labels = tifffile.imread(pred_path)

        img_id = base.replace("_pred_labels", "").replace("-img", "")
        gt_path = gt_map.get(img_id)
        if gt_path is None:
            img_id_with_img = base.replace("_pred_labels", "")
            gt_path = gt_map.get(img_id_with_img)
        if gt_path is None:
            skipped += 1
            continue

        gt = load_gt(gt_path)
        if gt is None:
            skipped += 1
            continue

        print(f"Processing: {base}")

        for thresh in args.thresholds:
            filtered = filter_label_mask(pred_labels, instance_scores_int, thresh)
            out_tif = os.path.join(output_dirs[thresh], pred_fname)
            tifffile.imwrite(out_tif, filtered)

            metrics = compute_metrics(gt, filtered)
            if metrics is None:
                continue

            n_original = count_instances(pred_labels)
            n_filtered = count_instances(filtered)
            n_removed = n_original - n_filtered

            all_rows.append({
                "Threshold": thresh,
                "Image": img_id,
                "N_Original": n_original,
                "N_Filtered": n_filtered,
                "N_Removed": n_removed,
                **metrics,
            })

    if skipped > 0:
        print(f"Skipped {skipped} files (missing pred or GT).")

    if not all_rows:
        print("No results collected. Check paths.")
        return

    df = pd.DataFrame(all_rows)
    df.to_csv(args.output_csv, index=False)
    print(f"\nSaved: {args.output_csv}  ({len(df)} rows)")

    print("\n" + "=" * 80)
    print("SUMMARY: mean metrics per threshold")
    print("=" * 80)
    summary = df.groupby("Threshold").agg(
        N_Images=("Image", "count"),
        N_Filtered_mean=("N_Filtered", "mean"),
        N_Removed_mean=("N_Removed", "mean"),
        mAP_mean=("mAP", "mean"),
        mAP_std=("mAP", "std"),
        CSI_50_mean=("CSI_50", "mean"),
        PQ_mean=("PQ", "mean"),
        Recall_mean=("Recall", "mean"),
        Precision_mean=("Precision", "mean"),
    ).reset_index()

    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 80)

    summary_csv = args.output_csv.replace(".csv", "_summary.csv")
    summary.to_csv(summary_csv, index=False)
    print(f"Saved summary: {summary_csv}")


if __name__ == "__main__":
    main()
