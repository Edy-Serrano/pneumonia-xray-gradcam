"""
Módulo de preparación de datos, auditoría de fuga (data leakage) y preprocesamiento
para el dataset Chest X-Ray Images (Pneumonia) de Kermany et al. (2018).

Curso: CC0D1 Deep Learning en Visión Artificial — UNI
"""

from __future__ import annotations

import hashlib
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

# Semillas oficiales del protocolo experimental (3 corridas independientes)
EXPERIMENT_SEEDS: List[int] = [42, 123, 999]
PRIMARY_SPLIT_SEED: int = 42

VALID_EXTENSIONS = {".jpeg", ".jpg", ".png"}
LABEL_MAP = {"NORMAL": 0, "PNEUMONIA": 1}
INV_LABEL_MAP = {0: "NORMAL", 1: "PNEUMONIA"}


def set_global_seed(seed: int = PRIMARY_SPLIT_SEED) -> None:
    """Fija semillas globales en Python, NumPy y PyTorch (CPU/GPU) para reproducibilidad."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def seed_worker(worker_id: int) -> None:
    """Asegura determinismo en los subprocesos paralelos de PyTorch DataLoader."""
    try:
        import torch

        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)
    except ImportError:
        pass


def find_chest_xray_root(download_path: str | Path) -> Path:
    """
    Localiza el directorio raíz real que contiene directamente 'train', 'val' y 'test',
    evitando la carpeta duplicada anidada 'chest_xray/chest_xray' y '__MACOSX' de Kaggle.
    """
    base = Path(download_path)
    required = {"train", "val", "test"}

    if required.issubset({p.name for p in base.iterdir() if p.is_dir()}):
        return base

    candidates: List[Path] = []
    for sub in base.rglob("*"):
        if not sub.is_dir() or "__MACOSX" in sub.parts:
            continue
        child_dirs = {p.name for p in sub.iterdir() if p.is_dir()}
        if required.issubset(child_dirs):
            candidates.append(sub)

    if not candidates:
        raise FileNotFoundError(
            f"No se encontró una carpeta con 'train/', 'val/' y 'test/' dentro de: {base}"
        )

    # Elegimos la ruta menos profunda para ignorar 'chest_xray/chest_xray'
    candidates.sort(key=lambda p: len(p.parts))
    return candidates[0]


def extract_patient_and_subtype(filename: str, cohort_scope: str) -> Tuple[str, str]:
    """
    Extrae el identificador de paciente/estudio y el subtipo clínico a partir del nombre de archivo.

    Notas sobre Kermany et al. (2018) en Kaggle:
    - En PNEUMONIA: 'person100_bacteria_475.jpeg' o 'person124_virus_238.jpeg'.
      Nota: El conjunto original 'test' fue anonimizado y renumerado de forma independiente
      desde 'person1', mientras que 'val' continúa la numeración de 'train' ('person1946+').
      Por ello se antepone 'cohort_scope' ('dev' para train+val vs. 'test' para el holdout oficial).
    - En NORMAL: 'IM-0115-0001.jpeg' o 'NORMAL2-IM-0383-0001.jpeg' (prefijo de estudio antes del contador).
    """
    stem = Path(filename).stem

    # Caso 1: Radiografías de neumonía con patrón person<ID>_<bacteria|virus>_<idx>
    m_person = re.match(r"^(person\d+)_(bacteria|virus)_\d+", stem, flags=re.IGNORECASE)
    if m_person:
        person_tag = m_person.group(1).lower()
        subtype = m_person.group(2).lower()
        return f"{cohort_scope}_{person_tag}", subtype

    # Caso 2: Formato alternativo Mendeley BACTERIA-<id>-<seq> / VIRUS-<id>-<seq>
    m_alt = re.match(r"^(bacteria|virus)-(\d+)-\d+", stem, flags=re.IGNORECASE)
    if m_alt:
        subtype = m_alt.group(1).lower()
        pid = m_alt.group(2)
        return f"{cohort_scope}_pneu_{pid}", subtype

    # Caso 3: Radiografías normales con patrón NORMAL2-IM-<id>-<seq> o IM-<id>-<seq>
    m_norm = re.match(r"^((?:NORMAL2-)?IM-\d+)(?:-\d+)?", stem, flags=re.IGNORECASE)
    if m_norm:
        study_id = m_norm.group(1).upper()
        return f"{cohort_scope}_{study_id}", "normal"

    # Caso general de respaldo
    return f"{cohort_scope}_{stem}", "unknown"


def compute_sha256(filepath: Path, chunk_size: int = 65536) -> str:
    """Calcula el hash SHA-256 exacto del archivo para detectar imágenes duplicadas entre particiones."""
    hasher = hashlib.sha256()
    with filepath.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def scan_raw_dataset(dataset_root: Path) -> pd.DataFrame:
    """
    Escanea únicamente las carpetas válidas train/val/test y NORMAL/PNEUMONIA,
    ignorando archivos ocultos '._*' y metadatos '__MACOSX'.
    """
    records: List[Dict[str, object]] = []

    for orig_split in ("train", "val", "test"):
        cohort_scope = "test" if orig_split == "test" else "dev"
        for class_name, label in LABEL_MAP.items():
            folder = dataset_root / orig_split / class_name
            if not folder.exists():
                raise FileNotFoundError(f"Falta la carpeta esperada: {folder}")

            for img_path in sorted(folder.iterdir()):
                if not img_path.is_file():
                    continue
                if img_path.name.startswith("._") or img_path.suffix.lower() not in VALID_EXTENSIONS:
                    continue

                patient_id, subtype = extract_patient_and_subtype(img_path.name, cohort_scope)
                if class_name == "NORMAL" and subtype == "unknown":
                    subtype = "normal"

                records.append(
                    {
                        "filepath": str(img_path.resolve()),
                        "relpath": f"{orig_split}/{class_name}/{img_path.name}",
                        "filename": img_path.name,
                        "orig_split": orig_split,
                        "class_name": class_name,
                        "label": label,
                        "subtype": subtype,
                        "patient_id": patient_id,
                        "sha256": compute_sha256(img_path),
                    }
                )

    return pd.DataFrame(records)


def build_leak_free_splits(
    raw_df: pd.DataFrame,
    n_splits: int = 7,
    seed: int = PRIMARY_SPLIT_SEED,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Construye las particiones definitivas 'train', 'val' y 'test' garantizando cero fuga:
    1. Mantiene intacto el conjunto 'test' oficial (624 imágenes, Kermany et al., 2018).
    2. Elimina de 'dev' (train+val originales) cualquier duplicado exacto por SHA-256 que exista
       en 'test' o duplicados redundantes internos que pudieran causar fuga.
    3. Divide 'dev' en ~85.7% train y ~14.3% val (n_splits=7) usando StratifiedGroupKFold
       agrupado estrictamente por 'patient_id' y estratificado por 'label'.
    """
    df = raw_df.copy()

    df_test = df[df["orig_split"] == "test"].copy()
    df_dev = df[df["orig_split"].isin(["train", "val"])].copy()

    # 1. Auditoría de duplicados exactos por contenido (SHA-256) contra test
    test_hashes = set(df_test["sha256"])
    leaked_hash_mask = df_dev["sha256"].isin(test_hashes)
    removed_test_collisions = int(leaked_hash_mask.sum())
    if removed_test_collisions > 0:
        df_dev = df_dev[~leaked_hash_mask].copy()

    # 2. Deduplicación exacta dentro de dev para evitar la misma placa repetida en train/val
    before_dedup = len(df_dev)
    df_dev = df_dev.drop_duplicates(subset=["sha256"], keep="first").copy()
    removed_dev_duplicates = before_dedup - len(df_dev)

    # 3. Partición agrupada por paciente y estratificada por etiqueta
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(
        sgkf.split(df_dev, y=df_dev["label"].values, groups=df_dev["patient_id"].values)
    )

    df_dev = df_dev.reset_index(drop=True)
    df_dev["split"] = "train"
    df_dev.loc[val_idx, "split"] = "val"
    df_test["split"] = "test"

    final_df = pd.concat([df_dev, df_test], ignore_index=True)

    audit_stats = {
        "raw_total_images": len(raw_df),
        "removed_sha256_collisions_with_test": removed_test_collisions,
        "removed_sha256_duplicates_within_dev": removed_dev_duplicates,
        "final_clean_images": len(final_df),
    }
    return final_df, audit_stats


def verify_zero_leakage(splits_df: pd.DataFrame) -> Dict[str, int]:
    """Ejecuta aserciones estrictas para certificar cero fuga entre train, val y test."""
    df_train = splits_df[splits_df["split"] == "train"]
    df_val = splits_df[splits_df["split"] == "val"]
    df_test = splits_df[splits_df["split"] == "test"]

    # Intersección de rutas de archivo
    assert set(df_train["filepath"]).isdisjoint(set(df_val["filepath"])), "Fuga de archivos train-val"
    assert set(df_train["filepath"]).isdisjoint(set(df_test["filepath"])), "Fuga de archivos train-test"
    assert set(df_val["filepath"]).isdisjoint(set(df_test["filepath"])), "Fuga de archivos val-test"

    # Intersección de pacientes
    p_train, p_val, p_test = (
        set(df_train["patient_id"]),
        set(df_val["patient_id"]),
        set(df_test["patient_id"]),
    )
    assert p_train.isdisjoint(p_val), "¡FUGA DETECTADA! Pacientes compartidos entre train y val."
    assert p_train.isdisjoint(p_test), "¡FUGA DETECTADA! Pacientes compartidos entre train y test."
    assert p_val.isdisjoint(p_test), "¡FUGA DETECTADA! Pacientes compartidos entre val y test."

    # Intersección de contenido binario SHA-256 contra test y entre train-val
    h_train, h_val, h_test = (
        set(df_train["sha256"]),
        set(df_val["sha256"]),
        set(df_test["sha256"]),
    )
    assert h_train.isdisjoint(h_val), "¡FUGA DETECTADA! Imágenes idénticas (SHA-256) entre train y val."
    assert h_train.isdisjoint(h_test), "¡FUGA DETECTADA! Imágenes idénticas (SHA-256) entre train y test."
    assert h_val.isdisjoint(h_test), "¡FUGA DETECTADA! Imágenes idénticas (SHA-256) entre val y test."

    return {
        "patient_overlap_train_val": len(p_train & p_val),
        "patient_overlap_train_test": len(p_train & p_test),
        "patient_overlap_val_test": len(p_val & p_test),
        "sha256_overlap_train_val": len(h_train & h_val),
        "sha256_overlap_train_test": len(h_train & h_test),
        "sha256_overlap_val_test": len(h_val & h_test),
    }


def compute_train_class_weights(splits_df: pd.DataFrame) -> Dict[str, float]:
    """
    Calcula pesos para compensar el desbalance usando EXCLUSIVAMENTE la partición 'train'.
    Devuelve 'pos_weight' (para BCEWithLogitsLoss) y pesos balanceados por clase.
    """
    df_train = splits_df[splits_df["split"] == "train"]
    n_neg = int((df_train["label"] == 0).sum())
    n_pos = int((df_train["label"] == 1).sum())
    n_total = n_neg + n_pos

    if n_neg == 0 or n_pos == 0:
        raise ValueError("La partición 'train' debe contener ambas clases.")

    return {
        "n_train_normal": n_neg,
        "n_train_pneumonia": n_pos,
        "pos_weight": round(n_neg / n_pos, 6),
        "weight_normal": round(n_total / (2.0 * n_neg), 6),
        "weight_pneumonia": round(n_total / (2.0 * n_pos), 6),
    }


def load_flattened_grayscale_subset(
    df_subset: pd.DataFrame,
    image_size: Tuple[int, int] = (64, 64),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Carga imágenes en escala de grises redimensionadas (por defecto 64x64 = 4096 features)
    escaladas a [0, 1] para la Etapa 2 (Regresión Logística y MLP).
    """
    n_samples = len(df_subset)
    n_features = image_size[0] * image_size[1]
    X = np.empty((n_samples, n_features), dtype=np.float32)
    y = df_subset["label"].to_numpy(dtype=np.int64)

    for idx, filepath in enumerate(df_subset["filepath"]):
        with Image.open(filepath) as img:
            img_gray = img.convert("L").resize(image_size, Image.Resampling.BILINEAR)
            X[idx] = np.asarray(img_gray, dtype=np.float32).ravel() / 255.0

    return X, y
