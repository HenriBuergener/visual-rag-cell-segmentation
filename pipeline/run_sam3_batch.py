#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Visual-RAG SAM 3 inference: for each image in ``--dataset-root``, retrieve a
similar reference image via FAISS, encode its bounding boxes as a SAM 3
visual prompt, and segment the target image.

Run:
    python -m pipeline.run_sam3_batch --dataset-root path/to/images \\
        --output-dir SAM3_RAG_Results --db-folder data
"""

import argparse
import os
import sys
import torch
import numpy as np
import cv2
import gc
import json
import time
from datetime import datetime
import tifffile

try:
    from sam3 import build_sam3_image_model
    from sam3.model.geometry_encoders import Prompt
except ImportError:
    print("ERROR: 'sam3' package not found. Install it first (see README).")
    sys.exit(1)

from pipeline.rag_retriever import RAGRetriever


class FindInputMock:
    def __init__(self, device):
        self.text_ids = torch.tensor([0], dtype=torch.long, device=device)
        self.img_ids = torch.tensor([0], dtype=torch.long, device=device)
        self.input_points = None
        self.input_boxes = None
        self.input_boxes_mask = None
        self.input_boxes_label = None


def aggressive_cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()


def load_image_as_tensor(path, device, target_size=1008):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not load image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0)
    img_tensor = torch.nn.functional.interpolate(
        img_tensor, size=(target_size, target_size), mode="bilinear", align_corners=False
    )
    return img_tensor.to(device)


def prepare_image_features(model, backbone_out):
    num_levels = model.num_feature_levels
    vis_feats = backbone_out["backbone_fpn"][-num_levels:]
    vis_pos_enc = backbone_out["vision_pos_enc"][-num_levels:]
    vis_feat_sizes = [x.shape[-2:] for x in vis_pos_enc]
    img_feats = [x.flatten(2).permute(2, 0, 1) for x in vis_feats]
    img_pos_embeds = [x.flatten(2).permute(2, 0, 1) for x in vis_pos_enc]
    return img_feats, img_pos_embeds, vis_feat_sizes


def xyxy_to_cxcywh_norm(box, width, height):
    x1, y1, x2, y2 = box
    w_box = x2 - x1
    h_box = y2 - y1
    cx = x1 + w_box / 2
    cy = y1 + h_box / 2
    return torch.tensor([[cx / width, cy / height, w_box / width, h_box / height]], dtype=torch.float32)


class SAM3Pipeline:
    def __init__(self, device="cuda"):
        self.device = device
        print("Initializing SAM3 model...")
        self.model = build_sam3_image_model(checkpoint_path=None, load_from_HF=True)
        self.model.to(self.device)
        self.model.eval()
        self.ref_embedding = None

    def prepare_reference(self, img_path, boxes_xywh, labels=None):
        """Encode a reference image + bounding boxes as a SAM 3 visual prompt."""
        raw_img = cv2.imread(img_path)
        if raw_img is None:
            raise ValueError(f"Reference image not found: {img_path}")
        real_h, real_w = raw_img.shape[:2]

        ref_tensor = load_image_as_tensor(img_path, self.device)

        if not isinstance(boxes_xywh, torch.Tensor):
            boxes_xywh = torch.tensor(boxes_xywh, dtype=torch.float32)

        if boxes_xywh.ndim == 1:
            boxes_xywh = boxes_xywh.unsqueeze(0)

        num_boxes = boxes_xywh.shape[0]

        x = boxes_xywh[:, 0]
        y = boxes_xywh[:, 1]
        w = boxes_xywh[:, 2]
        h = boxes_xywh[:, 3]

        cx = (x + w / 2) / real_w
        cy = (y + h / 2) / real_h
        w_norm = w / real_w
        h_norm = h / real_h

        ref_box_norm = torch.stack([cx, cy, w_norm, h_norm], dim=1)
        box_input = ref_box_norm.unsqueeze(1).to(self.device)

        if labels is None:
            box_labels = torch.ones((num_boxes, 1), dtype=torch.long, device=self.device)
        else:
            if not isinstance(labels, torch.Tensor):
                labels = torch.tensor(labels, dtype=torch.long)
            box_labels = labels.view(num_boxes, 1).to(self.device)

        box_mask = torch.zeros((1, num_boxes), dtype=torch.bool, device=self.device)

        with torch.no_grad():
            backbone_out = self.model.backbone.forward_image(ref_tensor)
            img_feats, img_pos_embeds, img_sizes = prepare_image_features(self.model, backbone_out)

            visual_prompt = Prompt(
                box_embeddings=box_input,
                box_labels=box_labels,
                box_mask=box_mask,
            )

            self.ref_embedding, _ = self.model.geometry_encoder(
                geo_prompt=visual_prompt,
                img_feats=img_feats,
                img_sizes=img_sizes,
                img_pos_embeds=img_pos_embeds,
            )

    def predict(self, target_path, score_threshold=0.35):
        if self.ref_embedding is None:
            raise RuntimeError("Reference not prepared!")

        raw_img = cv2.imread(target_path)
        if raw_img is None:
            return None, None, None
        real_h, real_w = raw_img.shape[:2]

        target_tensor = load_image_as_tensor(target_path, self.device)

        with torch.no_grad():
            backbone_out = self.model.backbone.forward_image(target_tensor)
            backbone_out["language_features"] = torch.zeros((0, 1, self.model.hidden_dim), device=self.device)
            backbone_out["language_mask"] = torch.zeros((1, 0), device=self.device, dtype=torch.bool)

            find_input = FindInputMock(self.device)
            geometric_prompt = Prompt(
                box_embeddings=torch.zeros(0, 1, 4, device=self.device),
                box_mask=torch.zeros(1, 0, device=self.device, dtype=torch.bool),
            )

            visual_prompt_mask = torch.zeros(
                (1, self.ref_embedding.shape[0]),
                device=self.device,
                dtype=torch.bool,
            )

            prompt, prompt_mask, backbone_out = self.model._encode_prompt(
                backbone_out, find_input, geometric_prompt,
                visual_prompt_embed=self.ref_embedding,
                visual_prompt_mask=visual_prompt_mask,
            )

            backbone_out, encoder_out, _ = self.model._run_encoder(backbone_out, find_input, prompt, prompt_mask)

            out = {"encoder_hidden_states": encoder_out["encoder_hidden_states"]}
            out, hs = self.model._run_decoder(
                memory=out["encoder_hidden_states"],
                pos_embed=encoder_out["pos_embed"],
                src_mask=encoder_out["padding_mask"],
                out=out,
                prompt=prompt,
                prompt_mask=prompt_mask,
                encoder_out=encoder_out,
            )

            self.model._run_segmentation_heads(
                out=out,
                backbone_out=backbone_out,
                img_ids=find_input.img_ids,
                vis_feat_sizes=encoder_out["vis_feat_sizes"],
                encoder_hidden_states=out["encoder_hidden_states"],
                prompt=prompt,
                prompt_mask=prompt_mask,
                hs=hs,
            )

            pred_logits = out["pred_logits"]
            pred_masks = out["pred_masks"]

            scores = pred_logits.sigmoid().squeeze()
            high_score_indices = torch.where(scores > score_threshold)[0]

            if len(high_score_indices) == 0:
                return None, None, raw_img

            label_mask = np.zeros((real_h, real_w), dtype=np.int32)
            instance_scores = {}
            sorted_indices = high_score_indices[torch.argsort(scores[high_score_indices])]

            current_id = 1
            for idx in sorted_indices:
                score_val = scores[idx].item()
                raw_mask_lowres = pred_masks[0, idx]
                mask_interpolated = torch.nn.functional.interpolate(
                    raw_mask_lowres.view(1, 1, raw_mask_lowres.shape[0], raw_mask_lowres.shape[1]),
                    size=(real_h, real_w), mode="bilinear", align_corners=False,
                ).squeeze()
                mask_binary = (mask_interpolated > 0.0).cpu().numpy().astype(bool)
                label_mask[mask_binary] = current_id
                instance_scores[current_id] = score_val
                current_id += 1

            return label_mask, instance_scores, raw_img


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
    p.add_argument("--dataset-root", default="CellBinDB",
                   help="Root folder with -img.tif images.")
    p.add_argument("--output-dir", default="SAM3_RAG_Results")
    p.add_argument("--db-folder", default="data",
                   help="Folder containing the FAISS index and metadata.")
    p.add_argument("--rag-rank", type=int, default=2,
                   help="k-th nearest neighbour (k=2 = leave-one-out).")
    p.add_argument("--score-threshold", type=float, default=0.35)
    p.add_argument("--max-images", type=int, default=0,
                   help="0 = process all images.")
    return p.parse_args()


def run_batch_processing(args):
    if not os.path.exists(args.dataset_root):
        print(f"Dataset root not found: {args.dataset_root}")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    json_output = os.path.join(args.output_dir, "sam3_metrics_extended.json")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        print("Starting SAM 3...")
        pipeline = SAM3Pipeline(device)
        print("Initializing RAG retriever...")
        retriever = RAGRetriever(db_folder=args.db_folder, dataset_root=args.dataset_root)
    except Exception as e:
        print(f"Initialization failed: {e}")
        return

    image_pairs = find_image_pairs(args.dataset_root)
    print(f"Found {len(image_pairs)} images.")

    if args.max_images > 0:
        image_pairs = image_pairs[: args.max_images]
        print(f"Limit active: processing {len(image_pairs)} images.")

    results_data = []

    for idx, (img_path, gt_mask_path) in enumerate(image_pairs):
        filename = os.path.basename(img_path)
        print(f"\n[{idx+1}/{len(image_pairs)}] Target: {filename}")
        start_time = time.time()
        status = "failed"
        ref_path = None

        try:
            ref_path, ref_boxes = retriever.find_best_prompt(img_path, retrieve_rank=args.rag_rank)
            print(f"   Ref: {os.path.basename(ref_path)} ({len(ref_boxes)} boxes)")
            ref_labels = [1] * len(ref_boxes)
            pipeline.prepare_reference(ref_path, boxes_xywh=ref_boxes, labels=ref_labels)

            pred_label_mask, pred_scores, raw_img = pipeline.predict(
                img_path, score_threshold=args.score_threshold
            )

            if pred_label_mask is not None:
                status = "success"
                base_name = os.path.splitext(filename)[0]

                save_mask_path = os.path.join(args.output_dir, f"{base_name}_pred_labels.tif")
                tifffile.imwrite(save_mask_path, pred_label_mask.astype(np.uint16))

                metadata = {
                    "image_name": filename,
                    "reference_image": os.path.basename(ref_path),
                    "reference_boxes": [
                        b.tolist() if isinstance(b, (np.ndarray, torch.Tensor)) else b
                        for b in ref_boxes
                    ],
                    "inference_time": round(time.time() - start_time, 4),
                    "instance_scores": pred_scores,
                    "parameters": {
                        "rag_rank": args.rag_rank,
                        "score_threshold": args.score_threshold,
                    },
                }

                with open(os.path.join(args.output_dir, f"{base_name}_meta.json"), "w") as f:
                    json.dump(metadata, f, indent=4)
            else:
                print("   No objects found.")
                status = "no_detection"

        except Exception as e:
            print(f"   Error: {e}")
            import traceback
            traceback.print_exc()
            status = "error"

        duration = time.time() - start_time
        results_data.append({
            "image": filename,
            "reference_used": os.path.basename(ref_path) if ref_path else "none",
            "duration": round(duration, 2),
            "status": status,
            "timestamp": datetime.now().isoformat(),
        })

        if (idx + 1) % 5 == 0:
            with open(json_output, "w") as f:
                json.dump(results_data, f, indent=4)

        aggressive_cleanup()

    with open(json_output, "w") as f:
        json.dump(results_data, f, indent=4)

    print(f"\nDone. Results in {args.output_dir}")


if __name__ == "__main__":
    args = parse_args()
    aggressive_cleanup()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            run_batch_processing(args)
    except KeyboardInterrupt:
        print("\nAborted by user.")
    except Exception as e:
        print(f"Critical error: {e}")
    finally:
        aggressive_cleanup()
