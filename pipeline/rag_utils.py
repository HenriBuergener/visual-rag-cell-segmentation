#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import torch
from transformers import AutoImageProcessor, AutoModel


# Default Hugging Face model id used in the thesis (DINOv3 ViT-B/16, d=768).
# This checkpoint is gated; run `huggingface-cli login` once before first use.
DEFAULT_DINOV3_MODEL = "facebook/dinov3-vitb16-pretrain-lvd1689m"


class EmbeddingEngine:
    def __init__(self, model_path=DEFAULT_DINOV3_MODEL):
        """
        Initialise DINOv3.

        ``model_path`` may be either a Hugging Face hub id (auto-download to the
        local HF cache on first use) or a path to a previously downloaded
        checkpoint folder.
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        local_candidate = os.path.join(os.getcwd(), model_path)
        if os.path.isdir(local_candidate):
            resolved = local_candidate
        elif os.path.isdir(model_path):
            resolved = model_path
        else:
            resolved = model_path

        try:
            self.processor = AutoImageProcessor.from_pretrained(resolved)
            self.model = AutoModel.from_pretrained(resolved)
            self.model.to(self.device)
            self.model.eval()
            print(f"DINOv3 ({self.device}) loaded from: {resolved}")
        except Exception as e:
            print(f"Failed to load DINOv3 from {resolved}: {e}")
            raise

    def get_embedding(self, image):
        """
        Compute a CLS-token embedding for a PIL image.
        L2-normalised so the FAISS IndexFlatIP returns cosine similarity.
        """
        if image.mode != "RGB":
            image = image.convert("RGB")

        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        last_hidden_states = outputs.last_hidden_state
        cls_token = last_hidden_states[:, 0, :]

        embedding = torch.nn.functional.normalize(cls_token, p=2, dim=1)
        return embedding.cpu().numpy().flatten()
