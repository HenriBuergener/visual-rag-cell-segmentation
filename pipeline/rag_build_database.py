#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build a FAISS RAG database (index + metadata + siblings) over a folder tree
of microscopy images. Expects each image to have an ``-img.tif`` suffix and a
matching ``-instancemask.tif`` (or ``-mask.tif``) in the same directory.

Run:
    python -m pipeline.rag_build_database --dataset-root path/to/images \\
        --output-dir custom_db/
"""

import argparse
import os
import cv2
import json
import faiss
import numpy as np
import pickle
from tqdm import tqdm

from pipeline.rag_utils import EmbeddingEngine
from pipeline.image_utils import load_microscopy_image


DEFAULT_INDEX_FILE = "cellbindb_whole_img_dinov3.index"
DEFAULT_META_FILE = "cellbindb_whole_img_metadata.pkl"
DEFAULT_SIBLING_FILE = "cellbindb_siblings.json"


def load_dataset_structure(root_path):
    pairs = []
    if not os.path.exists(root_path):
        print(f"Path not found: {root_path}")
        return []
    for root, dirs, files in os.walk(root_path):
        for file in files:
            if file.endswith("-img.tif"):
                img_path = os.path.join(root, file)
                mask_path = None
                for suffix in ("-instancemask.tif", "-mask.tif"):
                    check_path = os.path.join(root, file.replace("-img.tif", suffix))
                    if os.path.exists(check_path):
                        mask_path = check_path
                        break

                if mask_path:
                    pairs.append((img_path, mask_path))
    return pairs


def extract_bboxes_from_mask(mask_path):
    mask = cv2.imread(mask_path, -1)
    if mask is None:
        return []
    bboxes = []
    unique_ids = np.unique(mask)
    unique_ids = unique_ids[unique_ids != 0]

    for uid in unique_ids:
        y, x = np.where(mask == uid)
        if len(y) > 0:
            x_min, x_max = np.min(x), np.max(x)
            y_min, y_max = np.min(y), np.max(y)
            w = x_max - x_min
            h = y_max - y_min
            if w > 5 and h > 5:
                bboxes.append((int(x_min), int(y_min), int(w), int(h)))
    return bboxes


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", default="CellBinDB",
                   help="Root folder containing -img.tif / -instancemask.tif pairs.")
    p.add_argument("--output-dir", default=".",
                   help="Where to write the index and metadata files.")
    p.add_argument("--index-file", default=DEFAULT_INDEX_FILE)
    p.add_argument("--meta-file", default=DEFAULT_META_FILE)
    p.add_argument("--sibling-file", default=DEFAULT_SIBLING_FILE)
    p.add_argument("--model-path", default=None,
                   help="Override the DINOv3 model id / local path.")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    try:
        engine = EmbeddingEngine(args.model_path) if args.model_path else EmbeddingEngine()
    except Exception as e:
        print(f"Aborting: {e}")
        return

    data_pairs = load_dataset_structure(args.dataset_root)
    print(f"Found: {len(data_pairs)} images.")

    all_embeddings = []
    metadata_list = []
    sibling_map = {}

    print("Indexing...")
    for img_path, mask_path in tqdm(data_pairs):
        try:
            pil_img = load_microscopy_image(img_path)
            vec = engine.get_embedding(pil_img)
            boxes = extract_bboxes_from_mask(mask_path)
            rel_path = os.path.relpath(img_path, os.getcwd())

            all_embeddings.append(vec)
            metadata_list.append({
                "image_path": rel_path,
                "box": boxes[0] if boxes else [0, 0, 10, 10],
            })
            sibling_map[rel_path] = {"boxes": boxes}
        except Exception as e:
            print(f"Error on {img_path}: {e}")

    if all_embeddings:
        print("Saving database...")
        all_embeddings_np = np.array(all_embeddings).astype("float32")
        index = faiss.IndexFlatIP(all_embeddings_np.shape[1])
        index.add(all_embeddings_np)

        index_out = os.path.join(args.output_dir, args.index_file)
        meta_out = os.path.join(args.output_dir, args.meta_file)
        sib_out = os.path.join(args.output_dir, args.sibling_file)

        faiss.write_index(index, index_out)
        with open(meta_out, "wb") as f:
            pickle.dump(metadata_list, f)
        with open(sib_out, "w") as f:
            json.dump(sibling_map, f)

        print(f"Done. Files written:\n - {index_out}\n - {meta_out}\n - {sib_out}")


if __name__ == "__main__":
    main()
