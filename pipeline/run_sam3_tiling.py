#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tiling refinement on top of Visual RAG: split each image into a 2x2 grid with
overlap, freeze the global RAG embedding, and run SAM 3 on each upscaled tile.
Stitch the tile masks back together via center-crop stitching.

Run:
    python -m pipeline.run_sam3_tiling --dataset-root path/to/images \\
        --output-dir SAM3_Tiling_Batch_Results --db-folder data
"""

import argparse
import os
import sys
import torch
import numpy as np
import cv2
import json
import time
import tifffile

from pipeline.run_sam3_batch import (
    SAM3Pipeline,
    aggressive_cleanup,
    FindInputMock,
)
from pipeline.rag_retriever import RAGRetriever

try:
    from sam3.model.geometry_encoders import Prompt
except ImportError:
    print("ERROR: 'sam3' package not found. Install it first (see README).")
    sys.exit(1)


def load_tensor_from_array(img_array, device, target_size=1008):
    """Convert a numpy crop into a SAM 3 input tensor (upscaled to 1008x1008)."""
    img = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0)
    img_tensor = torch.nn.functional.interpolate(
        img_tensor, size=(target_size, target_size), mode="bilinear", align_corners=False
    )
    return img_tensor.to(device)


def predict_single_tile(pipeline, tile_image, score_threshold, start_id=1):
    if pipeline.ref_embedding is None:
        raise RuntimeError("Reference embedding missing!")

    tile_h, tile_w = tile_image.shape[:2]
    tile_tensor = load_tensor_from_array(tile_image, pipeline.device)

    with torch.no_grad():
        backbone_out = pipeline.model.backbone.forward_image(tile_tensor)
        backbone_out["language_features"] = torch.zeros((0, 1, pipeline.model.hidden_dim), device=pipeline.device)
        backbone_out["language_mask"] = torch.zeros((1, 0), device=pipeline.device, dtype=torch.bool)

        find_input = FindInputMock(pipeline.device)
        geo_prompt = Prompt(
            torch.zeros(0, 1, 4, device=pipeline.device),
            torch.zeros(1, 0, device=pipeline.device, dtype=torch.bool),
        )

        vis_mask = torch.zeros((1, pipeline.ref_embedding.shape[0]), device=pipeline.device, dtype=torch.bool)

        prompt, p_mask, backbone_out = pipeline.model._encode_prompt(
            backbone_out, find_input, geo_prompt,
            visual_prompt_embed=pipeline.ref_embedding, visual_prompt_mask=vis_mask,
        )

        backbone_out, enc_out, _ = pipeline.model._run_encoder(backbone_out, find_input, prompt, p_mask)

        out = {"encoder_hidden_states": enc_out["encoder_hidden_states"]}
        out, hs = pipeline.model._run_decoder(
            memory=out["encoder_hidden_states"],
            pos_embed=enc_out["pos_embed"],
            src_mask=enc_out["padding_mask"],
            out=out,
            prompt=prompt,
            prompt_mask=p_mask,
            encoder_out=enc_out,
        )

        pipeline.model._run_segmentation_heads(
            out=out, backbone_out=backbone_out, img_ids=find_input.img_ids,
            vis_feat_sizes=enc_out["vis_feat_sizes"],
            encoder_hidden_states=out["encoder_hidden_states"],
            prompt=prompt, prompt_mask=p_mask, hs=hs,
        )

        scores = out["pred_logits"].sigmoid().squeeze()
        high_score_indices = torch.where(scores > score_threshold)[0]

        tile_labels = np.zeros((tile_h, tile_w), dtype=np.int32)
        tile_scores = {}

        current_id = start_id
        sorted_indices = high_score_indices[torch.argsort(scores[high_score_indices])]

        for idx in sorted_indices:
            score_val = scores[idx].item()
            raw_mask = out["pred_masks"][0, idx]

            mask_interp = torch.nn.functional.interpolate(
                raw_mask.view(1, 1, raw_mask.shape[0], raw_mask.shape[1]),
                size=(tile_h, tile_w), mode="bilinear", align_corners=False,
            ).squeeze()

            mask_bin = (mask_interp > 0.0).cpu().numpy().astype(bool)
            tile_labels[mask_bin] = current_id
            tile_scores[current_id] = score_val
            current_id += 1

    return tile_labels, tile_scores, current_id


def process_image_with_tiling(pipeline, img_path, grid_size, overlap_px, tile_score_thresh):
    full_img = cv2.imread(img_path)
    if full_img is None:
        return None, None, None

    H, W = full_img.shape[:2]
    full_label_mask = np.zeros((H, W), dtype=np.int32)
    full_scores = {}

    step_h = int(np.ceil(H / grid_size[0]))
    step_w = int(np.ceil(W / grid_size[1]))

    global_id_counter = 1

    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            y_start_write = i * step_h
            x_start_write = j * step_w
            y_end_write = min(H, (i + 1) * step_h)
            x_end_write = min(W, (j + 1) * step_w)

            write_h = y_end_write - y_start_write
            write_w = x_end_write - x_start_write
            if write_h <= 0 or write_w <= 0:
                continue

            y1_input = max(0, y_start_write - overlap_px)
            x1_input = max(0, x_start_write - overlap_px)
            y2_input = min(H, y_end_write + overlap_px)
            x2_input = min(W, x_end_write + overlap_px)

            tile_img = full_img[y1_input:y2_input, x1_input:x2_input]

            tile_labels, tile_scores, next_id = predict_single_tile(
                pipeline, tile_img, tile_score_thresh, start_id=global_id_counter
            )
            global_id_counter = next_id
            full_scores.update(tile_scores)

            offset_y = y_start_write - y1_input
            offset_x = x_start_write - x1_input

            mask_crop = tile_labels[offset_y : offset_y + write_h, offset_x : offset_x + write_w]
            full_label_mask[y_start_write:y_end_write, x_start_write:x_end_write] = mask_crop

            aggressive_cleanup()

    return full_label_mask, full_scores, full_img


def find_image_pairs(root_dir):
    pairs = []
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith("-img.tif"):
                img_path = os.path.join(dirpath, filename)
                mask_filename = filename.replace("-img.tif", "-instancemask.tif")
                if not os.path.exists(os.path.join(dirpath, mask_filename)):
                    mask_filename = filename.replace("-img.tif", "-mask.tif")
                mask_path = os.path.join(dirpath, mask_filename)
                pairs.append((img_path, mask_path))
    return pairs


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", default="CellBinDB")
    p.add_argument("--output-dir", default="SAM3_Tiling_Batch_Results")
    p.add_argument("--db-folder", default="data")
    p.add_argument("--rag-rank", type=int, default=2)
    p.add_argument("--grid-size", type=int, nargs=2, default=[2, 2],
                   metavar=("ROWS", "COLS"))
    p.add_argument("--overlap-px", type=int, default=50)
    p.add_argument("--tile-score-threshold", type=float, default=0.25,
                   help="Per-tile confidence threshold; final τ=0.45 filter is applied via post_hoc_filter.py")
    p.add_argument("--max-images", type=int, default=0)
    return p.parse_args()


def run_batch_processing(args):
    if not os.path.exists(args.dataset_root):
        print(f"Dataset root not found: {args.dataset_root}")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        print("Initializing tiling pipeline (SAM 3 + RAG)...")
        pipeline = SAM3Pipeline(device)
        retriever = RAGRetriever(db_folder=args.db_folder, dataset_root=args.dataset_root)
    except Exception as e:
        print(f"Initialization failed: {e}")
        return

    image_pairs = find_image_pairs(args.dataset_root)
    print(f"Found {len(image_pairs)} images.")

    if args.max_images > 0:
        image_pairs = image_pairs[: args.max_images]

    grid_size = tuple(args.grid_size)

    for idx, (img_path, gt_mask_path) in enumerate(image_pairs):
        filename = os.path.basename(img_path)
        print(f"\n[{idx+1}/{len(image_pairs)}] Processing: {filename}")
        start_time = time.time()

        try:
            ref_path, ref_boxes = retriever.find_best_prompt(img_path, retrieve_rank=args.rag_rank)

            if len(ref_boxes) > 8:
                ref_boxes = ref_boxes[:8]

            print(f"   Ref: {os.path.basename(ref_path)} ({len(ref_boxes)} boxes)")

            pipeline.prepare_reference(ref_path, ref_boxes, labels=[1] * len(ref_boxes))

            pred_label_mask, pred_scores, raw_img = process_image_with_tiling(
                pipeline, img_path, grid_size, args.overlap_px, args.tile_score_threshold
            )

            if pred_label_mask is not None:
                n_pred = len(pred_scores)
                print(f"   Done. Found {n_pred} cells.")

                base_name = os.path.splitext(filename)[0]
                tifffile.imwrite(
                    os.path.join(args.output_dir, f"{base_name}_pred_labels.tif"),
                    pred_label_mask.astype(np.uint16),
                )

                metadata = {
                    "image_name": filename,
                    "method": "tiling_batch",
                    "inference_time": round(time.time() - start_time, 2),
                    "reference_image": os.path.basename(ref_path),
                    "instance_scores": pred_scores,
                    "parameters": {
                        "grid": list(grid_size),
                        "overlap": args.overlap_px,
                        "threshold": args.tile_score_threshold,
                    },
                }
                with open(os.path.join(args.output_dir, f"{base_name}_meta.json"), "w") as f:
                    json.dump(metadata, f, indent=4)
            else:
                print("   No objects found.")

        except Exception as e:
            print(f"   Error: {e}")
            import traceback
            traceback.print_exc()

        aggressive_cleanup()

    print(f"\nDone. Results in {args.output_dir}")


if __name__ == "__main__":
    args = parse_args()
    aggressive_cleanup()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            run_batch_processing(args)
    except KeyboardInterrupt:
        print("\nAborted by user.")
    finally:
        aggressive_cleanup()
