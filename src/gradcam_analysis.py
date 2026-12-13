"""
Evaluación profunda e interpretabilidad de la Etapa 5 (Paso 6):
1. Selección y calibración del umbral clínico de decisión exclusivamente sobre 'val'
   (Índice de Youden J y umbral de triaje clínico de alta sensibilidad).
2. Análisis cuantitativo y cualitativo de errores (FP y FN desglosados por subtipo bacteriano/viral).
3. Implementación pura en PyTorch + Pillow/Matplotlib de Grad-CAM (Selvaraju et al., 2017)
   sin depender de OpenCV (100 % compatible con Google Colab y servidores web headless).

Curso: CC0D1 Deep Learning en Visión Artificial — UNI
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from .custom_cnn import IMAGENET_MEAN, IMAGENET_STD, build_base_eval_transform
from .evaluation import compute_clinical_metrics


def sweep_decision_thresholds(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    min_thr: float = 0.05,
    max_thr: float = 0.95,
    num_points: int = 181,
    target_min_sensitivity: float = 0.96,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Evalúa una malla de umbrales sobre el conjunto de validación ('val') sin tocar 'test'.
    Devuelve la tabla de barrido y tres umbrales clave:
    - `default`: 0.50
    - `youden`: maximiza J = Sensibilidad + Especificidad - 1 en 'val'
    - `clinical`: maximiza Especificidad sujeto a Sensibilidad >= `target_min_sensitivity` en 'val'
    """
    thresholds = np.linspace(min_thr, max_thr, num_points)
    records = []
    for thr in thresholds:
        m = compute_clinical_metrics(y_val, val_probs, threshold=float(thr))
        m["youden_j"] = m["sensitivity"] + m["specificity"] - 1.0
        records.append(m)

    curve_df = pd.DataFrame(records)

    # 1. Óptimo de Youden en validación
    youden_row = curve_df.loc[curve_df["youden_j"].idxmax()]
    thr_youden = float(youden_row["threshold"])

    # 2. Umbral de tamizaje clínico (alta sensibilidad >= target_min_sensitivity con máxima especificidad)
    feasible = curve_df[curve_df["sensitivity"] >= target_min_sensitivity]
    if not feasible.empty:
        clin_row = feasible.sort_values(
            by=["specificity", "youden_j", "threshold"], ascending=[False, False, False]
        ).iloc[0]
    else:
        clin_row = youden_row
    thr_clinical = float(clin_row["threshold"])

    selected = {
        "default": 0.50,
        "youden": round(thr_youden, 4),
        "clinical": round(thr_clinical, 4),
    }
    return curve_df, selected


def build_error_analysis_table(
    df_test: pd.DataFrame,
    test_probs: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """
    Clasifica cada muestra de 'test' en TP, TN, FP o FN para el umbral indicado y añade
    margen de confianza para inspeccionar los errores más severos y fronterizos.
    """
    out = df_test.copy().reset_index(drop=True)
    out["pred_prob"] = np.asarray(test_probs, dtype=np.float64)
    out["pred_label"] = (out["pred_prob"] >= threshold).astype(int)

    outcomes = []
    for y_t, y_p in zip(out["label"], out["pred_label"]):
        if y_t == 1 and y_p == 1:
            outcomes.append("TP")
        elif y_t == 0 and y_p == 0:
            outcomes.append("TN")
        elif y_t == 0 and y_p == 1:
            outcomes.append("FP")
        else:
            outcomes.append("FN")

    out["outcome"] = outcomes
    out["error_margin"] = np.abs(out["pred_prob"] - threshold)
    return out


def compute_gradcam_mobilenet(
    model: nn.Module,
    pil_image: Image.Image,
    device: torch.device,
    threshold: float = 0.5,
    explain_mode: str = "predicted",
    image_size: int = 224,
) -> Dict[str, object]:
    """
    Calcula Grad-CAM (Selvaraju et al., 2017) sobre la última etapa convolucional de
    PneumoniaMobileNetV2 (`model.features`, salida 1280x7x7) usando `retain_grad()`
    para evitar conflictos con ReLU6(inplace=True) y sin requerir OpenCV.

    Parámetros:
    - `explain_mode="predicted"`: explica la decisión tomada (+logit si predice PNEUMONIA,
      -logit si predice NORMAL), garantizando mapas activos tanto en TP/FP como en TN/FN.
    - `explain_mode="pneumonia"`: explica siempre la evidencia a favor de PNEUMONIA (+logit).
    """
    model.eval()
    eval_tf = build_base_eval_transform(image_size=image_size)
    rgb_resized = (
        pil_image.convert("L")
        .resize((image_size, image_size), Image.Resampling.BILINEAR)
        .convert("RGB")
    )
    input_tensor = eval_tf(rgb_resized).unsqueeze(0).to(device)

    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        feat_maps = model.features(input_tensor)  # (1, 1280, 7, 7)
        feat_maps.retain_grad()
        pooled = model.pool(feat_maps)
        logit = model.classifier(pooled).squeeze()  # escalar
        prob_pneumonia = float(torch.sigmoid(logit).item())
        pred_label = int(prob_pneumonia >= threshold)

        if explain_mode == "predicted":
            target_score = logit if pred_label == 1 else -logit
            explained_class = "PNEUMONIA" if pred_label == 1 else "NORMAL"
        else:
            target_score = logit
            explained_class = "PNEUMONIA"

        target_score.backward()

    grads = feat_maps.grad[0]       # (1280, 7, 7)
    acts = feat_maps.detach()[0]    # (1280, 7, 7)

    # Pesos de importancia global por canal: alpha_k = media espacial del gradiente
    weights = grads.mean(dim=(1, 2), keepdim=True)  # (1280, 1, 1)
    cam = torch.relu((weights * acts).sum(dim=0))   # (7, 7)
    cam_np = cam.cpu().numpy()

    cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
    if cam_max - cam_min > 1e-8:
        cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
    else:
        cam_norm = np.zeros_like(cam_np, dtype=np.float32)

    # Interpolación bicúbica suave 7x7 -> 224x224 usando Pillow (sin depender de cv2)
    cam_pil = Image.fromarray(np.uint8(np.clip(cam_norm * 255.0, 0, 255)), mode="L")
    cam_resized = np.asarray(
        cam_pil.resize((image_size, image_size), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    cam_resized = np.clip(cam_resized, 0.0, 1.0)

    # Superposición cromática con mapa 'jet'
    cmap = matplotlib.colormaps["jet"]
    heatmap_rgb = cmap(cam_resized)[..., :3]  # float64 en [0, 1], shape (H, W, 3)
    base_rgb = np.asarray(rgb_resized, dtype=np.float32) / 255.0
    overlay_rgb = np.clip(0.58 * base_rgb + 0.42 * heatmap_rgb, 0.0, 1.0)

    # Fracción de energía de atención dentro de la caja torácica central [15%:85%, 15%:85%]
    h, w = cam_resized.shape
    y0, y1 = int(0.15 * h), int(0.85 * h)
    x0, x1 = int(0.15 * w), int(0.85 * w)
    total_energy = float(cam_resized.sum()) + 1e-8
    central_energy_ratio = float(cam_resized[y0:y1, x0:x1].sum()) / total_energy

    return {
        "prob_pneumonia": prob_pneumonia,
        "pred_label": pred_label,
        "explained_class": explained_class,
        "base_rgb": base_rgb,
        "heatmap": cam_resized,
        "overlay_rgb": overlay_rgb,
        "central_attention_ratio": central_energy_ratio,
    }
