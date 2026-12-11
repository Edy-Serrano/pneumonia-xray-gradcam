"""
Modelos de la Etapa 2 (Paso 3):
1. Línea base clásica: Regresión Logística L2 balanceada sobre píxeles 64x64 estandarizados.
2. Red neuronal densa: Perceptrón Multicapa (MLP) en PyTorch con Early Stopping sobre Val AUC.

Curso: CC0D1 Deep Learning en Visión Artificial — UNI
"""

from __future__ import annotations

import copy
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .data_utils import set_global_seed
from .evaluation import compute_clinical_metrics


def standardize_flattened_splits(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Ajusta StandardScaler EXCLUSIVAMENTE sobre X_train y transforma train, val y test
    para evitar fuga estadística de media y varianza.
    """
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train).astype(np.float32)
    X_val_sc = scaler.transform(X_val).astype(np.float32)
    X_test_sc = scaler.transform(X_test).astype(np.float32)
    return X_train_sc, X_val_sc, X_test_sc, scaler


def run_logistic_regression_seed(
    X_train_sc: np.ndarray,
    y_train: np.ndarray,
    X_val_sc: np.ndarray,
    y_val: np.ndarray,
    X_test_sc: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    C: float = 0.01,
) -> Tuple[List[Dict[str, object]], LogisticRegression]:
    """
    Entrena Regresión Logística L2 con pesos de clase balanceados para una semilla dada.
    Se permuta el orden de las muestras de entrenamiento según la semilla y se usa C=0.01
    para regularizar el espacio de alta dimensión (4,096 píxeles).
    """
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_train_sc))

    clf = LogisticRegression(
        C=C,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
    )
    t0 = time.perf_counter()
    clf.fit(X_train_sc[perm], y_train[perm])
    elapsed = time.perf_counter() - t0

    val_probs = clf.predict_proba(X_val_sc)[:, 1]
    test_probs = clf.predict_proba(X_test_sc)[:, 1]

    runs: List[Dict[str, object]] = []
    for split_name, y_true, probs in [("val", y_val, val_probs), ("test", y_test, test_probs)]:
        metrics = compute_clinical_metrics(y_true, probs, threshold=0.5)
        runs.append(
            {
                "stage_order": 1,
                "stage": "Etapa 2A (Línea Base)",
                "model_name": "Regresión Logística (64x64)",
                "seed": seed,
                "split": split_name,
                "train_time_sec": round(elapsed, 2),
                **metrics,
            }
        )
    return runs, clf


class PneumoniaMLP(nn.Module):
    """Perceptrón Multicapa (MLP) sobre vectores de píxeles aplanados (4,096 -> 256 -> 64 -> 1)."""

    def __init__(self, input_dim: int = 4096, dropout_p: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@torch.no_grad()
def predict_mlp_probs(
    model: nn.Module,
    X_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Obtiene probabilidades sigmoides de un MLP sobre un arreglo NumPy."""
    model.eval()
    probs_list: List[np.ndarray] = []
    for start in range(0, len(X_arr), batch_size):
        xb = torch.from_numpy(X_arr[start : start + batch_size]).to(device)
        logits = model(xb)
        probs_list.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs_list, axis=0)


def train_mlp_seed(
    X_train_sc: np.ndarray,
    y_train: np.ndarray,
    X_val_sc: np.ndarray,
    y_val: np.ndarray,
    X_test_sc: np.ndarray,
    y_test: np.ndarray,
    pos_weight_value: float,
    seed: int,
    device: torch.device,
    max_epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 6,
) -> Tuple[List[Dict[str, object]], Dict[str, List[float]], PneumoniaMLP]:
    """Entrena el MLP para una semilla dada con Early Stopping monitoreando AUC en validación."""
    set_global_seed(seed)

    g = torch.Generator()
    g.manual_seed(seed)

    train_ds = TensorDataset(
        torch.from_numpy(X_train_sc),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    drop_last = (len(train_ds) % batch_size) == 1
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=drop_last, generator=g
    )

    model = PneumoniaMLP(input_dim=X_train_sc.shape[1]).to(device)
    pos_w_tensor = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_auc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_auc": [],
    }

    y_val_tensor = torch.from_numpy(y_val.astype(np.float32)).to(device)
    X_val_tensor = torch.from_numpy(X_val_sc).to(device)

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * len(yb)
            n_seen += len(yb)

        train_loss = running_loss / max(n_seen, 1)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_loss = float(criterion(val_logits, y_val_tensor).item())
            val_probs = torch.sigmoid(val_logits).cpu().numpy()

        val_metrics = compute_clinical_metrics(y_val, val_probs, threshold=0.5)
        val_auc = val_metrics["auc"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        if val_auc > best_val_auc + 1e-5:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)

    val_probs_best = predict_mlp_probs(model, X_val_sc, device=device)
    test_probs_best = predict_mlp_probs(model, X_test_sc, device=device)

    runs: List[Dict[str, object]] = []
    for split_name, y_true, probs in [
        ("val", y_val, val_probs_best),
        ("test", y_test, test_probs_best),
    ]:
        metrics = compute_clinical_metrics(y_true, probs, threshold=0.5)
        runs.append(
            {
                "stage_order": 2,
                "stage": "Etapa 2B (Red Densa)",
                "model_name": "MLP (4096->256->64->1)",
                "seed": seed,
                "split": split_name,
                "best_epoch": best_epoch,
                "train_time_sec": round(elapsed, 2),
                **metrics,
            }
        )

    return runs, history, model
