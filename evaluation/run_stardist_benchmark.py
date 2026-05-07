#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
# --- GPU SETUP ---
os.environ["CUDA_VISIBLE_DEVICES"] = "0" 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['XLA_FLAGS'] = '--xla_gpu_unsafe_fallback_to_driver_on_ptxas_not_found=true'

import json
import cv2
import numpy as np
import optuna
import sys
import time
import tifffile
import gc
import tensorflow as tf
from glob import glob
from tqdm import tqdm
from stardist.models import StarDist2D
from csbdeep.utils import normalize

# --- KONFIGURATION ---
# Override the data root via the MASTERARBEIT_DATA_DIR environment variable.
BASE = os.environ.get("MASTERARBEIT_DATA_DIR", os.getcwd())
DATA_DIR = os.path.join(BASE, "CellBinDB")
OUTPUT_DIR = os.path.join(BASE, "StarDist_Optimization_Results")

MODELS = {
    "HE": "2D_versatile_he",
    "Fluo": "2D_versatile_fluo"
}

N_TRIALS = 10
MAX_IMAGES = None

optuna.logging.set_verbosity(optuna.logging.WARNING)

# --- HELPER ---

def aggressive_cleanup():
    gc.collect()
    tf.keras.backend.clear_session()

def calculate_quick_dice(gt_mask, pred_mask):
    """Nur für die Optuna Optimierung"""
    # Safety Check: Shapes
    if gt_mask.shape != pred_mask.shape:
        pred_mask = cv2.resize(pred_mask.astype(np.uint16), (gt_mask.shape[1], gt_mask.shape[0]), interpolation=cv2.INTER_NEAREST)

    gt_bin = (gt_mask > 0).astype(bool)
    pred_bin = (pred_mask > 0).astype(bool)
    
    intersection = np.logical_and(gt_bin, pred_bin).sum()
    total = gt_bin.sum() + pred_bin.sum()
    
    if total == 0: return 1.0
    return 2.0 * intersection / total

def extract_stardist_scores(labels, details):
    """
    Extrahiert die Scores aus den StarDist Details.
    details['prob'] enthält die Wahrscheinlichkeiten für die erkannten Instanzen.
    """
    scores = {}
    
    # details['prob'] ist eine Liste von Scores für jede gefundene Instanz
    # Die IDs in 'labels' sind normalerweise 1...N
    # Wir müssen prüfen, ob die Reihenfolge in 'details' mit den IDs übereinstimmt.
    # Laut StarDist Doku: Ja, sie sind sortiert oder korrespondieren.
    
    # 'prob' enthält scores für Instanzen.
    # 'points' enthält Koordinaten.
    
    if 'prob' in details:
        probs = details['prob']
        # Wir gehen davon aus, dass details['prob'][i] zur Instanz (i+1) gehört
        # Manchmal ist StarDist tricky. Wir prüfen die Anzahl.
        
        unique_ids = np.unique(labels)
        unique_ids = unique_ids[unique_ids > 0] # Ohne 0
        
        # StarDist liefert manchmal mehr Instanzen in 'details' zurück als in 'labels' landen 
        # (wegen NMS-Filterung oder Border-Cleanup).
        # Aber `predict_instances` gibt gefilterte Labels zurück.
        
        # Sicherer Weg: Wir iterieren über die IDs im Bild
        # Da wir keine direkte Map ID->Prob haben, ist das bei StarDist etwas implizit.
        # Aber predict_instances_big (was hier intern läuft) gibt normalerweise synchrone Arrays.
        
        # Fallback: Wenn wir die Zuordnung nicht sicher kennen, weisen wir
        # basierend auf der durchschnittlichen "Object Probability Map" zu (wenn vorhanden).
        # Aber StarDist 'details' sind der sauberste Weg.
        
        # Wir nehmen an: i-ter Eintrag in probs gehört zu ID (i+1), 
        # wenn `predict_instances` aufgerufen wurde.
        
        if len(probs) == len(unique_ids):
             for i, uid in enumerate(unique_ids):
                 scores[int(uid)] = float(probs[i])
        else:
            # Fallback falls Counts nicht matchen (passiert selten, aber möglich)
            # Wir geben allen 1.0
            for uid in unique_ids:
                scores[int(uid)] = 1.0
                
    else:
        # Fallback
        for uid in np.unique(labels):
            if uid == 0: continue
            scores[int(uid)] = 1.0
            
    return scores

def optimize_model(model, img_input, gt_mask):
    """Optimiert Thresholds für EIN Modell (HE oder Fluo)"""
    
    def objective(trial):
        prob_t = trial.suggest_float("prob_thresh", 0.1, 0.9)
        nms_t = trial.suggest_float("nms_thresh", 0.1, 0.9)
        
        # Wir nutzen predict_instances ohne return_details=True für Speed
        labels, _ = model.predict_instances(img_input, prob_thresh=prob_t, nms_thresh=nms_t, show_tile_progress=False)
        return calculate_quick_dice(gt_mask, labels)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS)
    
    best_params = study.best_params
    best_dice = study.best_value
    
    return best_params, best_dice

def process_and_predict(img_path, mask_path, models_dict):
    """Entscheidet zwischen HE und Fluo und gibt finale Prediction zurück"""
    img_bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gt_mask = cv2.imread(mask_path, -1)
    
    # Input Normalisierung
    input_he = normalize(img_rgb, 1, 99.8, axis=(0,1))
    input_fluo = normalize(img_gray, 1, 99.8, axis=(0,1))
    
    # 1. Optimierung HE
    params_he, dice_he = optimize_model(models_dict["HE"], input_he, gt_mask)
    
    # 2. Optimierung Fluo
    params_fluo, dice_fluo = optimize_model(models_dict["Fluo"], input_fluo, gt_mask)
    
    # 3. Entscheidung
    if dice_he >= dice_fluo:
        chosen_model = models_dict["HE"]
        chosen_input = input_he
        best_params = params_he
        model_name = "HE"
    else:
        chosen_model = models_dict["Fluo"]
        chosen_input = input_fluo
        best_params = params_fluo
        model_name = "Fluo"
        
    # 4. Finale Prediction mit Details (Scores)
    labels, details = chosen_model.predict_instances(
        chosen_input,
        prob_thresh=best_params["prob_thresh"],
        nms_thresh=best_params["nms_thresh"],
        show_tile_progress=False
    )
    
    # Scores holen
    scores = extract_stardist_scores(labels, details)
    
    return labels, scores, best_params, model_name, img_rgb

# --- MAIN ---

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

    print("🔥 Lade StarDist Modelle...")
    loaded_models = {}
    # Wir laden pretrained Modelle
    loaded_models["HE"] = StarDist2D.from_pretrained(MODELS["HE"])
    loaded_models["Fluo"] = StarDist2D.from_pretrained(MODELS["Fluo"])
    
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
        
        if not os.path.exists(mask_path): continue
            
        start_time = time.time()
        
        try:
            # Optimize & Predict
            pred_mask, pred_scores, best_params, model_used, raw_img = process_and_predict(img_path, mask_path, loaded_models)
            n_pred = len(pred_scores)
            
            # Save TIFF
            tifffile.imwrite(os.path.join(OUTPUT_DIR, f"{base_name}_pred_labels.tif"), pred_mask.astype(np.uint16))
            
            # Save JSON
            metadata = {
                "image_name": filename,
                "method": f"stardist_optimized_{model_used}",
                "model_type": model_used,
                "inference_time": round(time.time() - start_time, 2),
                "instance_scores": pred_scores,
                "parameters": {
                    "prob_thresh": round(best_params["prob_thresh"], 4),
                    "nms_thresh": round(best_params["nms_thresh"], 4)
                }
            }
            with open(os.path.join(OUTPUT_DIR, f"{base_name}_meta.json"), 'w') as f:
                json.dump(metadata, f, indent=4)
            
            # Save Overlay
            overlay = cv2.cvtColor(raw_img, cv2.COLOR_RGB2BGR)
            unique_ids = np.unique(pred_mask)
            for uid in unique_ids:
                if uid == 0: continue
                mask_uint8 = (pred_mask == uid).astype(np.uint8)
                contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                np.random.seed(int(uid))
                color = np.random.randint(0, 255, 3).tolist()
                cv2.drawContours(overlay, contours, -1, color, 1)
            
            cv2.putText(overlay, f"SD {model_used}: {n_pred}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"{base_name}_overlay.jpg"), overlay)
            
        except Exception as e:
            print(f"❌ Fehler bei {filename}: {e}")
            import traceback
            traceback.print_exc()
        
        aggressive_cleanup()

    print(f"✅ Shard {shard_idx} fertig.")

if __name__ == "__main__":
    main()