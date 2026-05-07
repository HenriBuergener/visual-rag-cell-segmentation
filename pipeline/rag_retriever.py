#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import faiss
import pickle
import json
import numpy as np
import random

from pipeline.rag_utils import EmbeddingEngine
from pipeline.image_utils import load_microscopy_image


INDEX_FILENAME = "cellbindb_whole_img_dinov3.index"
META_FILENAME = "cellbindb_whole_img_metadata.pkl"
SIBLING_FILENAME = "cellbindb_siblings.json"


class RAGRetriever:
    def __init__(self, db_folder="data", dataset_root="CellBinDB", model_path=None):
        """
        Load the prebuilt FAISS index and metadata.

        Args:
            db_folder: directory containing the .index, .pkl, and siblings.json
                       (default: ``data/`` shipped with this repo).
            dataset_root: directory containing the actual reference images
                          referred to in the metadata (path resolution falls
                          back to walking this tree).
            model_path: optional override for the DINOv3 checkpoint passed to
                        ``EmbeddingEngine``.
        """
        self.base_path = os.getcwd()
        self.dataset_folder_name = dataset_root

        index_path = os.path.join(db_folder, INDEX_FILENAME)
        meta_path = os.path.join(db_folder, META_FILENAME)
        sibling_path = os.path.join(db_folder, SIBLING_FILENAME)

        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f"FAISS index not found: {index_path}\n"
                "Either ship the prebuilt index in ./data/ or build a new one "
                "via `python -m pipeline.rag_build_database`."
            )

        self.index = faiss.read_index(index_path)
        print(f"RAG loaded: {self.index.ntotal} images in index.")

        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)

        self.siblings = {}
        if os.path.exists(sibling_path):
            with open(sibling_path, "r") as f:
                self.siblings = json.load(f)
        else:
            print("Warning: no siblings file found. Box selection will be limited.")

        self.engine = EmbeddingEngine(model_path) if model_path else EmbeddingEngine()

    def get_query_embedding(self, image_path):
        """Compute embedding for a full image."""
        pil_img = load_microscopy_image(image_path)
        return self.engine.get_embedding(pil_img)

    def _resolve_path(self, rel_path):
        """Locate the actual file on disk for a metadata-relative path."""
        p1 = os.path.join(self.base_path, rel_path)
        if os.path.exists(p1):
            return p1

        p2 = os.path.join(self.base_path, self.dataset_folder_name, rel_path)
        if os.path.exists(p2):
            return p2

        return None

    def find_best_prompt(self, target_image_path, num_siblings=4, retrieve_rank=1):
        """
        Locate the most similar reference image and sample its bounding boxes.

        Args:
            retrieve_rank (int): 1 = nearest neighbour (or self), 2 = leave-one-out, etc.
        """
        query_vec = self.get_query_embedding(target_image_path)
        query_vec = np.array([query_vec]).astype("float32")

        k = max(2, retrieve_rank)
        distances, indices = self.index.search(query_vec, k)

        if indices.shape[1] < retrieve_rank:
            actual_idx = indices[0][0]
            score = distances[0][0]
            print("Warning: index has fewer entries than requested rank. Using best match.")
        else:
            actual_idx = indices[0][retrieve_rank - 1]
            score = distances[0][retrieve_rank - 1]

        if actual_idx == -1:
            raise ValueError("FAISS search failed.")

        match_meta = self.metadata[actual_idx]
        rel_path = match_meta["image_path"]

        full_ref_path = self._resolve_path(rel_path)

        if full_ref_path is None:
            filename = os.path.basename(rel_path)
            for root, _, files in os.walk(os.path.join(self.base_path, self.dataset_folder_name)):
                if filename in files:
                    full_ref_path = os.path.join(root, filename)
                    break
            if not full_ref_path:
                raise FileNotFoundError(f"Reference image not found: {rel_path}")

        all_boxes = []
        keys_to_check = [rel_path, os.path.basename(rel_path)]

        for key in keys_to_check:
            if key in self.siblings:
                all_boxes = self.siblings[key]["boxes"]
                break

        if not all_boxes:
            target_name = os.path.basename(rel_path)
            for k_, v in self.siblings.items():
                if os.path.basename(k_) == target_name:
                    all_boxes = v["boxes"]
                    break

        if not all_boxes:
            all_boxes = [match_meta["box"]]

        if len(all_boxes) > num_siblings:
            selected_boxes = random.sample(all_boxes, num_siblings)
        else:
            selected_boxes = all_boxes

        print(
            f"RAG (rank {retrieve_rank}): {os.path.basename(full_ref_path)} "
            f"(score: {score:.4f}) -> {len(all_boxes)} available, {len(selected_boxes)} selected."
        )

        return full_ref_path, selected_boxes
