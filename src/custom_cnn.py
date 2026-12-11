"""
Modelo y entrenamiento de la Etapa 3 (Paso 4):
Red Neuronal Convolucional propia (CustomPneumoniaCNN) diseñada y entrenada desde cero
(from scratch, sin pesos preentrenados y sin Data Augmentation para aislar el aporte
de la estructura convolucional 2D en la Tabla Maestra).

Curso: CC0D1 Deep Learning en Visión Artificial — UNI
"""

from __future__ import annotations

import copy
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .data_utils import PRIMARY_SPLIT_SEED, seed_worker, set_global_seed
from .evaluation import compute_clinical_metrics

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_base_eval_transform(image_size: int = 224) -> transforms.Compose:
    """Transformación determinista sin aumento de datos (usada en Etapa 3 y en val/test)."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def preload_grayscale_cache_u8(
    splits_df: pd.DataFrame,
    image_size: Tuple[int, int] = (224, 224),
) -> Dict[str, np.ndarray]:
    """
    Pre-decodifica las radiografías en RAM como matrices uint8 (224x224) en escala de grises (~280 MB total).
    Acelera >8x las épocas en Google Colab para las 3 semillas y sigue entregando objetos PIL RGB
    compatibles con cualquier transformación de torchvision (incluido Data Augmentation en Etapa 4).
    """
    cache: Dict[str, np.ndarray] = {}
    for fp in splits_df["filepath"].unique():
        with Image.open(fp) as img:
            gray = img.convert("L").resize(image_size, Image.Resampling.BILINEAR)
            cache[fp] = np.asarray(gray, dtype=np.uint8)
    return cache


class CachedChestXRayDataset(Dataset):
    """Dataset PyTorch que sirve imágenes PIL RGB desde caché uint8 o disco."""

    def __init__(
        self,
        df_split: pd.DataFrame,
        transform=None,
        image_cache: Optional[Dict[str, np.ndarray]] = None,
    ):
        self.filepaths = df_split["filepath"].tolist()
        self.labels = df_split["label"].astype(np.float32).tolist()
        self.patient_ids = df_split["patient_id"].tolist()
        self.transform = transform
        self.image_cache = image_cache

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int):
        fp = self.filepaths[idx]
        if self.image_cache is not None and fp in self.image_cache:
            image = Image.fromarray(self.image_cache[fp], mode="L").convert("RGB")
        else:
            with Image.open(fp) as img:
                image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return image, label


class ConvBlock(nn.Module):
    """Bloque convolucional estándar: Conv2d(3x3) -> BatchNorm2d -> ReLU -> MaxPool2d(2x2)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomPneumoniaCNN(nn.Module):
    """
    CNN propia diseñada y entrenada desde cero para radiografías 224x224:
    - 4 bloques convolucionales progresivos: 3 -> 16 -> 32 -> 64 -> 128 canales
      (reducción espacial: 224 -> 112 -> 56 -> 28 -> 14).
    - Global Average Pooling (AdaptiveAvgPool2d(1, 1)) + Dropout(0.4) + Linear(128 -> 1).
    - Inicialización explícita Kaiming He para activaciones ReLU.
    """

    def __init__(self, in_channels: int = 3, dropout_p: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels, 16),   # (B, 16, 112, 112)
            ConvBlock(16, 32),            # (B, 32, 56, 56)
            ConvBlock(32, 64),            # (B, 64, 28, 28)
            ConvBlock(64, 128),           # (B, 128, 14, 14)
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_p),
            nn.Linear(128, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        pooled = self.pool(feat)
        return self.classifier(pooled).squeeze(-1)


@torch.no_grad()
def evaluate_pytorch_classifier(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evalúa pérdida media y devuelve (loss, y_true, y_prob) sobre un DataLoader."""
    model.eval()
    total_loss = 0.0
    n_total = 0
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        loss = criterion(logits, yb)

        batch_len = len(yb)
        total_loss += float(loss.item()) * batch_len
        n_total += batch_len

        all_targets.append(yb.cpu().numpy())
        all_probs.append(torch.sigmoid(logits).cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    return total_loss / max(n_total, 1), y_true, y_prob


def train_custom_cnn_seed(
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
    num_workers: int = 2,
) -> Tuple[List[Dict[str, object]], Dict[str, List[float]], CustomPneumoniaCNN]:
    """Entrena CustomPneumoniaCNN desde cero (sin augmentation) para una semilla dada."""
    set_global_seed(seed)
    eval_tf = build_base_eval_transform(image_size=224)

    g = torch.Generator()
    g.manual_seed(seed)
    pin_mem = device.type == "cuda"

    train_ds = CachedChestXRayDataset(df_train, transform=eval_tf, image_cache=image_cache)
    val_ds = CachedChestXRayDataset(df_val, transform=eval_tf, image_cache=image_cache)
    test_ds = CachedChestXRayDataset(df_test, transform=eval_tf, image_cache=image_cache)

    drop_last = (len(train_ds) % batch_size) == 1
    actual_workers = 0 if image_cache is not None else num_workers

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last,
        num_workers=actual_workers,
        pin_memory=pin_mem,
        worker_init_fn=seed_worker if actual_workers > 0 else None,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=actual_workers, pin_memory=pin_mem
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=actual_workers, pin_memory=pin_mem
    )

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
        running_loss = 0.0
        seen = 0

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
        val_loss, y_val_true, val_probs = evaluate_pytorch_classifier(
            model, val_loader, criterion, device
        )
        val_auc = compute_clinical_metrics(y_val_true, val_probs, threshold=0.5)["auc"]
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

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)

    _, y_val_true, val_probs_best = evaluate_pytorch_classifier(model, val_loader, criterion, device)
    _, y_test_true, test_probs_best = evaluate_pytorch_classifier(
        model, test_loader, criterion, device
    )

    runs: List[Dict[str, object]] = []
    for split_name, y_t, probs in [
        ("val", y_val_true, val_probs_best),
        ("test", y_test_true, test_probs_best),
    ]:
        metrics = compute_clinical_metrics(y_t, probs, threshold=0.5)
        runs.append(
            {
                "stage_order": 3,
                "stage": "Etapa 3 (CNN Propia)",
                "model_name": "CNN Propia desde cero (224x224)",
                "seed": seed,
                "split": split_name,
                "best_epoch": best_epoch,
                "train_time_sec": round(elapsed, 2),
                **metrics,
            }
        )

    return runs, history, model
