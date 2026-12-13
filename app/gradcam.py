"""
Núcleo de inferencia de la app: modelo, preprocesamiento y Grad-CAM.

Es autocontenido (no importa nada de `src/`) para poder desplegarse solo con la carpeta `app/`.
El preprocesamiento replica el del entrenamiento: escala de grises -> 224x224 (bilinear) -> RGB
-> normalización de ImageNet. Grad-CAM sigue a Selvaraju et al. (2017) sobre la salida de
`model.features` (1280 x 7 x 7), sin depender de OpenCV.

Uso estrictamente académico (curso CC0D1 - UNI). No es una herramienta de diagnóstico.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ("NORMAL", "PNEUMONIA")

# Umbrales de respaldo si el checkpoint no los trae (valores calibrados en `val` en el cuaderno).
DEFAULT_THRESHOLD = 0.50


class PneumoniaMobileNetV2(nn.Module):
    """MobileNetV2 con cabeza binaria (un logit). Misma arquitectura que en el entrenamiento."""

    def __init__(self, pretrained: bool = False, dropout_p: float = 0.3):
        super().__init__()
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_p),
            nn.Linear(backbone.last_channel, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x).squeeze(-1)


def load_model(path: str | Path, device: torch.device) -> Tuple[PneumoniaMobileNetV2, Dict[str, object]]:
    """Carga el checkpoint exportado por el cuaderno y devuelve (modelo en eval, metadatos)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"No se encontró el checkpoint en '{path}'. Copia 'best_mobilenetv2.pt' "
            "(generado por el cuaderno en outputs/models/) dentro de la carpeta app/."
        )
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError):
        # El checkpoint es un archivo propio del equipo; si trae tipos no permitidos
        # por weights_only (p. ej. escalares de NumPy), se carga en modo completo.
        ckpt = torch.load(path, map_location=device, weights_only=False)

    model = PneumoniaMobileNetV2(pretrained=False, dropout_p=float(ckpt.get("dropout_p", 0.3)))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    meta = {
        "seed": ckpt.get("seed"),
        "val_auc": ckpt.get("val_auc"),
        "default_threshold": float(ckpt.get("default_threshold", DEFAULT_THRESHOLD)),
        "youden_threshold": _as_float(ckpt.get("optimal_threshold")),
        "screening_threshold": _as_float(ckpt.get("screening_threshold")),
    }
    return model, meta


def _as_float(value) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


_EVAL_TF = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
)


def preprocess(pil_image: Image.Image) -> Tuple[torch.Tensor, np.ndarray]:
    """Devuelve (tensor 1x3x224x224 normalizado, imagen base RGB float en [0, 1] de 224x224)."""
    gray = pil_image.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    rgb = gray.convert("RGB")
    tensor = _EVAL_TF(rgb).unsqueeze(0)
    base_rgb = np.asarray(rgb, dtype=np.float32) / 255.0
    return tensor, base_rgb


def looks_like_color_photo(pil_image: Image.Image, tol: float = 12.0) -> bool:
    """Heurística simple: una radiografía es casi de un solo canal; una foto a color, no."""
    arr = np.asarray(pil_image.convert("RGB").resize((64, 64)), dtype=np.float32)
    spread = np.abs(arr[..., 0] - arr[..., 1]).mean() + np.abs(arr[..., 1] - arr[..., 2]).mean()
    return bool(spread > tol)


def _normalize_map(cam: np.ndarray) -> np.ndarray:
    lo, hi = float(cam.min()), float(cam.max())
    if hi - lo < 1e-8:
        return np.zeros_like(cam, dtype=np.float32)
    return ((cam - lo) / (hi - lo)).astype(np.float32)


def _upsample(cam_7x7: np.ndarray) -> np.ndarray:
    img = Image.fromarray(np.uint8(np.clip(cam_7x7 * 255.0, 0, 255)), mode="L")
    big = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    return np.clip(np.asarray(big, dtype=np.float32) / 255.0, 0.0, 1.0)


def _overlay(base_rgb: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    jet = matplotlib.colormaps["jet"](heatmap)[..., :3]
    mixed = np.clip(0.58 * base_rgb + 0.42 * jet, 0.0, 1.0)
    return (mixed * 255).astype(np.uint8)


def analyze(model: nn.Module, pil_image: Image.Image, device: torch.device) -> Dict[str, object]:
    """
    Una sola pasada hacia delante y hacia atrás. Devuelve el logit, la puntuación sigmoide y los
    dos mapas Grad-CAM posibles (evidencia a favor de PNEUMONIA y a favor de NORMAL), de modo que
    la interfaz pueda elegir cuál mostrar según el umbral sin volver a calcular nada.

    La puntuación es la salida sigmoide del modelo; NO es una probabilidad calibrada.
    """
    model.eval()
    tensor, base_rgb = preprocess(pil_image)
    tensor = tensor.to(device)

    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        feats = model.features(tensor)          # (1, 1280, 7, 7)
        feats.retain_grad()                     # evita problemas con ReLU6(inplace=True)
        logit = model.classifier(model.pool(feats)).squeeze()
        score = float(torch.sigmoid(logit).item())
        logit.backward()

    grads = feats.grad[0]                       # (1280, 7, 7)
    acts = feats.detach()[0]
    weights = grads.mean(dim=(1, 2), keepdim=True)
    raw = (weights * acts).sum(dim=0)           # (7, 7); positivo = evidencia a favor de PNEUMONIA

    cam_pneumonia = _upsample(_normalize_map(torch.relu(raw).cpu().numpy()))
    cam_normal = _upsample(_normalize_map(torch.relu(-raw).cpu().numpy()))

    return {
        "score": score,
        "logit": float(logit.item()),
        "base_rgb": base_rgb,
        "cam_pneumonia": cam_pneumonia,
        "cam_normal": cam_normal,
        "overlay_pneumonia": _overlay(base_rgb, cam_pneumonia),
        "overlay_normal": _overlay(base_rgb, cam_normal),
    }


def decide(score: float, threshold: float) -> str:
    return CLASS_NAMES[int(score >= threshold)]
