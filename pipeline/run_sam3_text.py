#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Text-prompting baseline: segment with SAM 3 using only a natural-language
prompt (default: ``"cell"``).

Run:
    python -m pipeline.run_sam3_text --dataset-root path/to/images \\
        --output-dir SAM3_Text_Results --text-prompt "cell"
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
import tifffile
from PIL import Image

try:
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
except ImportError:
    print("ERROR: 'sam3' package not found. Install it first (see README).")
    sys.exit(1)


def aggressive_cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()


class SAM3TextPipeline:
    def __init__(self, device="cuda", conf_threshold=0.40):
        self.device = device
        self.conf_threshold = conf_threshold
        print("Initializing SAM 3 text model...")
        self.model = build_sam3_image_model(checkpoint_path=None, load_from_HF=True)
        self.model.to(self.device)
        self.model.eval()
        self.processor = Sam3Processor(self.model, confidence_threshold=conf_threshold)

    def predict(self, img_path, text_prompt):
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")

        raw_pil = Image.open(img_path).convert("RGB")
        w, h = raw_pil.size
        raw_cv2 = cv2.cvtColor(np.array(raw_pil), cv2.COLOR_RGB2BGR)

        with torch.no_grad():
            inference_state = self.processor.set_image(raw_pil)
            self.processor.reset_all_prompts(inference_state)
            inference_state = self.processor.set_text_prompt(state=inference_state, prompt=text_prompt)

            if "masks" not in inference_state:
                return None, None, raw_cv2

            pred_masks = inference_state["masks"]
            pred_scores = inference_state["scores"]

            if pred_masks is None or pred_masks.numel() == 0:
                return None, None, raw_cv2

            scores = pred_scores.flatten()
            keep_indices = scores > self.conf_threshold

            if not keep_indices.any():
                return None, None, raw_cv2

            final_masks = pred_masks[keep_indices]
            final_scores = scores[keep_indices]

            label_mask = np.zeros((h, w), dtype=np.int32)
            instance_scores = {}
            sorted_indices = torch.argsort(final_scores)

            current_id = 1
            for idx in sorted_indices:
                score_val = final_scores[idx].item()
                mask_tensor = final_masks[idx]

                if mask_tensor.ndim == 3:
                    mask_tensor = mask_tensor.squeeze(0)

                if mask_tensor.shape[-2:] != (h, w):
                    mask_tensor = torch.nn.functional.interpolate(
                        mask_tensor.view(1, 1, mask_tensor.shape[0], mask_tensor.shape[1]),
                        size=(h, w), mode="bilinear", align_corners=False,
                    ).squeeze()

                if mask_tensor.min() < 0 or mask_tensor.max() > 1.5:
                    mask_tensor = torch.sigmoid(mask_tensor)

                mask_binary = (mask_tensor > 0.5).cpu().numpy().astype(bool)
                label_mask[mask_binary] = current_id
                instance_scores[current_id] = score_val
                current_id += 1

            return label_mask, instance_scores, raw_cv2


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
                   help="Root folder containing -img.tif images.")
    p.add_argument("--output-dir", default="SAM3_Text_Results")
    p.add_argument("--text-prompt", default="cell",
                   help="Natural-language prompt for SAM 3.")
    p.add_argument("--confidence", type=float, default=0.40)
    p.add_argument("--max-images", type=int, default=0)
    return p.parse_args()


def run_batch_processing(args):
    if not os.path.exists(args.dataset_root):
        print(f"Dataset root not found: {args.dataset_root}")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        print(f"Starting SAM 3 text pipeline with prompt: '{args.text_prompt}'")
        pipeline = SAM3TextPipeline(device, conf_threshold=args.confidence)
    except Exception as e:
        print(f"Initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return

    image_pairs = find_image_pairs(args.dataset_root)
    print(f"Found {len(image_pairs)} images.")

    if args.max_images > 0:
        image_pairs = image_pairs[: args.max_images]

    for idx, (img_path, gt_mask_path) in enumerate(image_pairs):
        filename = os.path.basename(img_path)
        print(f"\n[{idx+1}/{len(image_pairs)}] Target: {filename}")
        start_time = time.time()

        try:
            pred_label_mask, pred_scores, raw_img = pipeline.predict(img_path, text_prompt=args.text_prompt)

            if pred_label_mask is not None:
                n_pred = len(pred_scores)
                print(f"   Pred: {n_pred} cells")

                base_name = os.path.splitext(filename)[0]
                save_mask_path = os.path.join(args.output_dir, f"{base_name}_pred_labels.tif")
                tifffile.imwrite(save_mask_path, pred_label_mask.astype(np.uint16))

                metadata = {
                    "image_name": filename,
                    "pipeline_type": "text_prompt",
                    "text_prompt": args.text_prompt,
                    "inference_time": round(time.time() - start_time, 4),
                    "instance_scores": pred_scores,
                    "parameters": {"confidence_threshold": args.confidence},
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
    except Exception as e:
        print(f"Critical error: {e}")
    finally:
        aggressive_cleanup()
