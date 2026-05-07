#!/usr/bin/env python
# -*- coding: utf-8 -*-

import cv2
import numpy as np
from PIL import Image


def load_microscopy_image(path):
    """
    Lädt 16-bit TIF und konvertiert sie sicher zu 8-bit RGB PIL Images.
    """
    img = cv2.imread(path, -1)

    if img is None:
        raise FileNotFoundError(f"Bild nicht gefunden: {path}")

    if img.dtype == np.uint16:
        img_float = img.astype(np.float32)
        min_val = np.min(img_float)
        max_val = np.max(img_float)

        if max_val > min_val:
            img_norm = (img_float - min_val) / (max_val - min_val) * 255.0
        else:
            img_norm = img_float - min_val

        img = img_norm.astype(np.uint8)

    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif len(img.shape) == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return Image.fromarray(img)
