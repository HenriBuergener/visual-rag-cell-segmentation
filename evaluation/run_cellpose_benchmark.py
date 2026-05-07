#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import json
import cv2
import numpy as np
import torch
import optuna
import time
import tifffile
import gc
from glob import glob
from tqdm import tqdm
from cellpose import models, utils

# ---------------------------------------------------------
# KONFIGURATION
# ---------------------------------------------------------
# Override the data root via the MASTERARBEIT_DATA_DIR environment variable.
BASE = os.environ.get("MASTERARBEIT_DATA_DIR", os.getcwd())
DATA_DIR = os.path.join(BASE, "CellBinDB")
OUTPUT_DIR = os.path.join(BASE, "Cellpose_Optimization_Results")

MODEL_TYPE = "cyto3"
N_TRIALS = 15
USE_GPU = torch.cuda.is_available()
MAX_IMAGES = None  

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ---------------------------------------------------------
# HELPER
# ---------------------------------------------------------

def aggressive_cleanup():
    gc.collect()
    torch.cuda.empty_cache()

def extract_cellpose_scores(masks, flows):
    """Extrahiert Confidence Scores pro Zelle aus den Flows"""
    if len(flows) >= 3:
        prob_map = flows[2] # Cell Probability Map
    else:
        return {int(i): 1.0 for i in np.unique(masks) if i > 0}

    unique_ids = np.unique(masks)
    scores = {}
    
    # Safety Check: Shapes müssen passen
    if prob_map.shape != masks.shape:
        # Falls Probability Map anders ist (z.B. durch Resampling issues), resize sie
        prob_map = cv2.resize(prob_map, (masks.shape[1], masks.shape[0]), interpolation=cv2.INTER_NEAREST)

    for uid in unique_ids:
        if uid == 0: continue
        cell_mask = (masks == uid)
        # Score ist der Durchschnitt der Probability Map in diesem Bereich
        mean_prob = np.mean(prob_map[cell_mask])
        scores[int(uid)] = float(mean_prob)
        
    return scores

def calculate_quick_dice(gt_mask, pred_mask):
    """
    Berechnet Dice für Optuna.
    Enthält jetzt Safety-Resize, falls Cellpose Shapes vermasselt.
    """
    # 1. Shape Mismatch Fix
    if gt_mask.shape != pred_mask.shape:
        # Resize Prediction auf GT Größe (Nearest Neighbor für Masken!)
        pred_mask = cv2.resize(pred_mask.astype(np.uint8), 
                               (gt_mask.shape[1], gt_mask.shape[0]), 
                               interpolation=cv2.INTER_NEAREST)

    gt_bin = (gt_mask > 0).astype(bool)
    pred_bin = (pred_mask > 0).astype(bool)
    
    intersection = np.logical_and(gt_bin, pred_bin).sum()
    total = gt_bin.sum() + pred_bin.sum()
    
    if total == 0: return 1.0
    return 2.0 * intersection / total

def optimize_and_predict(img_path, mask_path, model):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    gt_mask = cv2.imread(mask_path, -1)
    
    # Oracle Diameter
    try:
        oracle_diameter = utils.diameters(gt_mask)[0]
    except:
        oracle_diameter = 30.0
    
    if oracle_diameter < 5: oracle_diameter = 5.0

    # Optuna Loop
    def objective(trial):
        flow_thresh = trial.suggest_float("flow_threshold", 0.1, 0.9)
        cellprob_thresh = trial.suggest_float("cellprob_threshold", -3.0, 1.0)
        
        # WICHTIG: resample=True erzwingen!
        # Das verhindert den Shape Mismatch Fehler bei v4+
        masks, _, _ = model.eval(
            img, 
            diameter=oracle_diameter, 
            channels=[0,0], 
            flow_threshold=flow_thresh, 
            cellprob_threshold=cellprob_thresh, 
            resample=True  # <--- FIX: Auf True gesetzt
        )
        return calculate_quick_dice(gt_mask, masks)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS)
    
    best_params = study.best_params
    
    # Finale Prediction
    best_masks, flows, _ = model.eval(
        img, 
        diameter=oracle_diameter, 
        channels=[0,0], 
        flow_threshold=best_params["flow_threshold"], 
        cellprob_threshold=best_params["cellprob_threshold"], 
        resample=True
    )
    
    # Double Check Shape (falls v4 buggy ist)
    if best_masks.shape != gt_mask.shape:
        best_masks = cv2.resize(best_masks.astype(np.uint16), 
                                (gt_mask.shape[1], gt_mask.shape[0]), 
                                interpolation=cv2.INTER_NEAREST)

    scores = extract_cellpose_scores(best_masks, flows)
    
    return best_masks, scores, best_params, oracle_diameter, img

# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():
    if len(sys.argv) >= 3:
        shard_idx = int(sys.argv[1])
        num_shards = int(sys.argv[2])
        print(f"🔀 Shard Mode: {shard_idx + 1}/{num_shards}")
    else:
        shard_idx = 0
        num_shards = 1
        print("🚀 Single Mode")

    if not os.path.exists(DATA_DIR):
        print(f"❌ Pfad nicht gefunden: {DATA_DIR}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Modell initialisieren
    # Hinweis: In v3/4 ist 'models.Cellpose' oft besser als 'models.CellposeModel'
    # Wir nutzen CellposeModel, da es direkter ist, ignorieren aber Warnings.
    print(f"🔥 Lade Cellpose Model: {MODEL_TYPE} (GPU={USE_GPU})")
    model = models.CellposeModel(gpu=USE_GPU, model_type=MODEL_TYPE)
    
    all_images = sorted([y for x in os.walk(DATA_DIR) for y in glob(os.path.join(x[0], '*-img.tif'))])
    my_images = all_images[shard_idx::num_shards]
    
    if MAX_IMAGES is not None:
        my_images = my_images[:MAX_IMAGES]
        
    print(f"📋 Bearbeite {len(my_images)} Bilder in diesem Shard.")

    for img_path in tqdm(my_images, desc=f"Worker {shard_idx}"):
        filename = os.path.basename(img_path)
        base_name = os.path.splitext(filename)[0].replace("-img", "")
        
        dir_name = os.path.dirname(img_path)
        mask_path = os.path.join(dir_name, filename.replace("-img.tif", "-instancemask.tif"))
        if not os.path.exists(mask_path): 
            mask_path = os.path.join(dir_name, filename.replace("-img.tif", "-mask.tif"))
        
        if not os.path.exists(mask_path):
            continue
            
        start_time = time.time()
        
        try:
            pred_mask, pred_scores, best_params, diam, raw_img_rgb = optimize_and_predict(img_path, mask_path, model)
            n_pred = len(pred_scores)
            
            # Speichern
            tifffile.imwrite(os.path.join(OUTPUT_DIR, f"{base_name}_pred_labels.tif"), pred_mask.astype(np.uint16))
            
            metadata = {
                "image_name": filename,
                "method": "cellpose_optimized_oracle",
                "model_type": MODEL_TYPE,
                "inference_time": round(time.time() - start_time, 2),
                "instance_scores": pred_scores,
                "parameters": {
                    "diameter": round(diam, 2),
                    "flow_threshold": round(best_params["flow_threshold"], 4),
                    "cellprob_threshold": round(best_params["cellprob_threshold"], 4)
                }
            }
            with open(os.path.join(OUTPUT_DIR, f"{base_name}_meta.json"), 'w') as f:
                json.dump(metadata, f, indent=4)
            
            # Overlay
            overlay = cv2.cvtColor(raw_img_rgb, cv2.COLOR_RGB2BGR)
            unique_ids = np.unique(pred_mask)
            for uid in unique_ids:
                if uid == 0: continue
                mask_uint8 = (pred_mask == uid).astype(np.uint8)
                contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                np.random.seed(int(uid))
                color = np.random.randint(0, 255, 3).tolist()
                cv2.drawContours(overlay, contours, -1, color, 1)
            
            cv2.putText(overlay, f"CP Opt: {n_pred}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"{base_name}_overlay.jpg"), overlay)
            
        except Exception as e:
            print(f"❌ Fehler bei {filename}: {e}")
            # Optional: Stacktrace für Debugging
            # import traceback; traceback.print_exc()
        
        aggressive_cleanup()

    print(f"✅ Shard {shard_idx} fertig.")

if __name__ == "__main__":
    aggressive_cleanup()
    main()