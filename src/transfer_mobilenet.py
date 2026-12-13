"""
Modelos y entrenamiento de la Etapa 4 (Paso 5):
1. Image Augmentation clínicamente válido para radiografías pediátricas AP de tórax.
2. Ablación intermedia: CNN Propia + Augmentation Clínico (3 semillas).
3. Transfer Learning con MobileNetV2 (IMAGENET1K_V1) en dos fases:
   - Fase A (Extracción): backbone congelado (BatchNorm en eval) entrenando solo el clasificador.
   - Fase B (Fine-Tuning): descongelamiento selectivo de los bloques profundos features[14:].

Curso: CC0D1 Deep Learning en Visión Artificial — UNI
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

from .custom_cnn import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    CachedChestXRayDataset,
    CustomPneumoniaCNN,
    build_base_eval_transform,
    evaluate_pytorch_classifier,
)
from .data_utils import seed_worker, set_global_seed
from .evaluation import compute_clinical_metrics


def build_clinical_train_transform(image_size: int = 224) -> transforms.Compose:
    """
    Aumento de datos con sentido anatómico para radiografías de tórax AP:
    - Rotación leve (±10°), traslación (±5%) y escala moderada (92%–105%) con relleno negro.
    - Variación suave de brillo y contraste (±10%) simulando diferencias de exposición kVp.
    - SIN volteo vertical ni horizontal (preserva situs cardíaco izquierdo y marcas R/L).
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomAffine(
                degrees=10,
                translate=(0.05, 0.05),
                scale=(0.92, 1.05),
                fill=0,
            ),
            transforms.ColorJitter(brightness=0.10, contrast=0.10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class PneumoniaMobileNetV2(nn.Module):
    """
    MobileNetV2 adaptada a clasificación binaria radiológica (logit escalar).
    Expone `self.features` (último bloque `features[18]` ideal para Grad-CAM) y `self.classifier`.
    """

    def __init__(self, pretrained: bool = True, dropout_p: float = 0.3):
        super().__init__()
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        in_features = backbone.last_channel  # 1280 en MobileNetV2 estándar
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x).squeeze(-1)


def configure_mobilenet_phase(
    model: PneumoniaMobileNetV2,
    unfreeze_from: Optional[int] = None,
) -> None:
    """
    Configura qué bloques de `model.features` se entrenan:
    - `unfreeze_from=None`: Fase A (todo `features` congelado, solo `classifier` entrenable).
    - `unfreeze_from=14`: Fase B (descongela `features[14:]` + `classifier`).
    """
    for idx, block in enumerate(model.features):
        trainable = unfreeze_from is not None and idx >= unfreeze_from
        for param in block.parameters():
            param.requires_grad = trainable

    for param in model.classifier.parameters():
        param.requires_grad = True


def set_mobilenet_train_mode(
    model: PneumoniaMobileNetV2,
    unfreeze_from: Optional[int] = None,
) -> None:
    """
    Pone en modo `.train()` únicamente los bloques descongelados y el clasificador,
    manteniendo los bloques congelados en `.eval()` para no corromper las estadísticas
    BatchNorm2d preentrenadas en ImageNet.
    """
    model.classifier.train()
    for idx, block in enumerate(model.features):
        if unfreeze_from is not None and idx >= unfreeze_from:
            block.train()
        else:
            block.eval()


def train_custom_cnn_with_aug_seed(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    pos_weight_value: float,
    seed: int,
    device: torch.device,
    image_cache: Optional[Dict[str, np.ndarray]] = None,
    batch_size: int = 32,
    max_epochs: int = 22,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 6,
) -> Tuple[List[Dict[str, object]], Dict[str, List[float]], CustomPneumoniaCNN]:
    """Entrena CustomPneumoniaCNN CON aumento de datos clínico (ablación Etapa 4A)."""
    set_global_seed(seed)
    train_tf = build_clinical_train_transform(image_size=224)
    eval_tf = build_base_eval_transform(image_size=224)

    g = torch.Generator()
    g.manual_seed(seed)
    pin_mem = device.type == "cuda"

    train_ds = CachedChestXRayDataset(df_train, transform=train_tf, image_cache=image_cache)
    val_ds = CachedChestXRayDataset(df_val, transform=eval_tf, image_cache=image_cache)
    test_ds = CachedChestXRayDataset(df_test, transform=eval_tf, image_cache=image_cache)

    drop_last = (len(train_ds) % batch_size) == 1
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=drop_last,
        num_workers=0, pin_memory=pin_mem, generator=g,
    )
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=pin_mem)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=pin_mem)

    model = CustomPneumoniaCNN(in_channels=3, dropout_p=0.4).to(device)
    pos_w = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_val_auc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_auc": []}

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss, seen = 0.0, 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(yb)
            seen += len(yb)

        train_loss = running_loss / max(seen, 1)
        val_loss, y_val_t, val_probs = evaluate_pytorch_classifier(model, val_loader, criterion, device)
        val_auc = compute_clinical_metrics(y_val_t, val_probs, threshold=0.5)["auc"]
        scheduler.step(val_auc)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        if val_auc > best_val_auc + 1e-5:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    dt = time.perf_counter() - t0
    model.load_state_dict(best_state)

    _, y_val_t, val_probs_best = evaluate_pytorch_classifier(model, val_loader, criterion, device)
    _, y_test_t, test_probs_best = evaluate_pytorch_classifier(model, test_loader, criterion, device)

    runs: List[Dict[str, object]] = []
    for sp_name, y_t, probs_sp in [("val", y_val_t, val_probs_best), ("test", y_test_t, test_probs_best)]:
        m = compute_clinical_metrics(y_t, probs_sp, threshold=0.5)
        runs.append(
            {
                "stage_order": 4,
                "stage": "Etapa 4A (CNN + Augmentation)",
                "model_name": "CNN Propia + Augmentation",
                "seed": seed,
                "split": sp_name,
                "best_epoch": best_epoch,
                "train_time_sec": round(dt, 2),
                **m,
            }
        )
    return runs, history, model


def train_mobilenet_two_phase_seed(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    pos_weight_value: float,
    seed: int,
    device: torch.device,
    image_cache: Optional[Dict[str, np.ndarray]] = None,
    batch_size: int = 32,
    frozen_epochs: int = 6,
    finetune_epochs: int = 14,
    unfreeze_from: int = 14,
    lr_head: float = 1e-3,
    lr_finetune: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int = 5,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, List[float]], PneumoniaMobileNetV2]:
    """
    Ejecuta Transfer Learning con MobileNetV2 en dos fases para una semilla dada:
    - Devuelve `frozen_runs` (Etapa 4B), `finetune_runs` (Etapa 4C), `history` y el mejor modelo afinado.
    """
    set_global_seed(seed)
    train_tf = build_clinical_train_transform(image_size=224)
    eval_tf = build_base_eval_transform(image_size=224)

    g = torch.Generator()
    g.manual_seed(seed)
    pin_mem = device.type == "cuda"

    train_ds = CachedChestXRayDataset(df_train, transform=train_tf, image_cache=image_cache)
    val_ds = CachedChestXRayDataset(df_val, transform=eval_tf, image_cache=image_cache)
    test_ds = CachedChestXRayDataset(df_test, transform=eval_tf, image_cache=image_cache)

    drop_last = (len(train_ds) % batch_size) == 1
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=drop_last,
        num_workers=0, pin_memory=pin_mem, generator=g,
    )
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=pin_mem)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=pin_mem)

    model = PneumoniaMobileNetV2(pretrained=True, dropout_p=0.3).to(device)
    pos_w = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_auc": [], "phase": []}

    # === FASE A: Extracción de características (backbone congelado) ===
    configure_mobilenet_phase(model, unfreeze_from=None)
    opt_head = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr_head, weight_decay=weight_decay
    )

    best_frozen_auc = -1.0
    best_frozen_epoch = 0
    best_frozen_state = copy.deepcopy(model.state_dict())
    t0_frozen = time.perf_counter()

    for epoch in range(1, frozen_epochs + 1):
        set_mobilenet_train_mode(model, unfreeze_from=None)
        running_loss, seen = 0.0, 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt_head.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt_head.step()
            running_loss += float(loss.item()) * len(yb)
            seen += len(yb)

        train_loss = running_loss / max(seen, 1)
        val_loss, y_val_t, val_probs = evaluate_pytorch_classifier(model, val_loader, criterion, device)
        val_auc = compute_clinical_metrics(y_val_t, val_probs, threshold=0.5)["auc"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)
        history["phase"].append(0.0)

        if val_auc > best_frozen_auc + 1e-5:
            best_frozen_auc = val_auc
            best_frozen_epoch = epoch
            best_frozen_state = copy.deepcopy(model.state_dict())

    dt_frozen = time.perf_counter() - t0_frozen
    model.load_state_dict(best_frozen_state)

    _, y_val_t, val_probs_frz = evaluate_pytorch_classifier(model, val_loader, criterion, device)
    _, y_test_t, test_probs_frz = evaluate_pytorch_classifier(model, test_loader, criterion, device)

    frozen_runs: List[Dict[str, object]] = []
    for sp_name, y_t, probs_sp in [("val", y_val_t, val_probs_frz), ("test", y_test_t, test_probs_frz)]:
        m = compute_clinical_metrics(y_t, probs_sp, threshold=0.5)
        frozen_runs.append(
            {
                "stage_order": 5,
                "stage": "Etapa 4B (Transfer Congelado)",
                "model_name": "MobileNetV2 Congelada + Aug",
                "seed": seed,
                "split": sp_name,
                "best_epoch": best_frozen_epoch,
                "train_time_sec": round(dt_frozen, 2),
                **m,
            }
        )

    # === FASE B: Fine-Tuning parcial de los últimos bloques (features[unfreeze_from:]) ===
    configure_mobilenet_phase(model, unfreeze_from=unfreeze_from)
    opt_ft = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr_finetune, weight_decay=weight_decay
    )
    sched_ft = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt_ft, mode="max", factor=0.5, patience=2
    )

    best_ft_auc = best_frozen_auc
    best_ft_epoch = best_frozen_epoch
    best_ft_state = copy.deepcopy(best_frozen_state)
    no_improve = 0
    t0_ft = time.perf_counter()

    for ft_ep in range(1, finetune_epochs + 1):
        global_ep = frozen_epochs + ft_ep
        set_mobilenet_train_mode(model, unfreeze_from=unfreeze_from)
        running_loss, seen = 0.0, 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt_ft.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt_ft.step()
            running_loss += float(loss.item()) * len(yb)
            seen += len(yb)

        train_loss = running_loss / max(seen, 1)
        val_loss, y_val_t, val_probs = evaluate_pytorch_classifier(model, val_loader, criterion, device)
        val_auc = compute_clinical_metrics(y_val_t, val_probs, threshold=0.5)["auc"]
        sched_ft.step(val_auc)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)
        history["phase"].append(1.0)

        if val_auc > best_ft_auc + 1e-5:
            best_ft_auc = val_auc
            best_ft_epoch = global_ep
            best_ft_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    dt_total = dt_frozen + (time.perf_counter() - t0_ft)
    model.load_state_dict(best_ft_state)

    _, y_val_t, val_probs_ft = evaluate_pytorch_classifier(model, val_loader, criterion, device)
    _, y_test_t, test_probs_ft = evaluate_pytorch_classifier(model, test_loader, criterion, device)

    finetune_runs: List[Dict[str, object]] = []
    for sp_name, y_t, probs_sp in [("val", y_val_t, val_probs_ft), ("test", y_test_t, test_probs_ft)]:
        m = compute_clinical_metrics(y_t, probs_sp, threshold=0.5)
        finetune_runs.append(
            {
                "stage_order": 6,
                "stage": "Etapa 4C (Transfer Fine-Tuning)",
                "model_name": "MobileNetV2 Fine-Tuning + Aug",
                "seed": seed,
                "split": sp_name,
                "best_epoch": best_ft_epoch,
                "train_time_sec": round(dt_total, 2),
                **m,
            }
        )

    return frozen_runs, finetune_runs, history, model


def save_deployment_checkpoint(
    model: PneumoniaMobileNetV2,
    save_path: Path,
    seed: int,
    best_epoch: int,
    val_auc: float,
    optimal_threshold: float = 0.5,
    screening_threshold: Optional[float] = None,
) -> None:
    """Exporta un checkpoint portable en CPU (~9 MB) listo para Grad-CAM (Paso 6) y la App Web (Paso 7)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "architecture": "PneumoniaMobileNetV2",
        "backbone": "mobilenet_v2_IMAGENET1K_V1",
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "val_auc": float(val_auc),
        "default_threshold": 0.5,
        "optimal_threshold": float(optimal_threshold),
        "screening_threshold": float(screening_threshold) if screening_threshold is not None else None,
        "imagenet_mean": IMAGENET_MEAN,
        "imagenet_std": IMAGENET_STD,
        "image_size": 224,
        "dropout_p": 0.3,
        "class_names": ["NORMAL", "PNEUMONIA"],
        "gradcam_target_layer": "features.18",
        "state_dict": cpu_state,
    }
    torch.save(payload, save_path)
