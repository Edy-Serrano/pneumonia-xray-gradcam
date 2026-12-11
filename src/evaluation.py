"""
Motor unificado de evaluación clínica y gestión de la Tabla Maestra de Experimentos
(Sensibilidad, Especificidad, AUC-ROC, F1-Score y Exactitud con 3 semillas).

Curso: CC0D1 Deep Learning en Visión Artificial — UNI
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

METRIC_COLUMNS = ["sensitivity", "specificity", "auc", "f1", "accuracy"]
PRETTY_METRIC_NAMES = {
    "sensitivity": "Sensibilidad",
    "specificity": "Especificidad",
    "auc": "AUC-ROC",
    "f1": "F1-Score",
    "accuracy": "Exactitud (ref.)",
}


def compute_clinical_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Calcula las métricas clínicas exigidas para el dominio de imágenes médicas:
    - Sensibilidad (Recall clase PNEUMONIA = TP / (TP + FN))
    - Especificidad (Recall clase NORMAL = TN / (TN + FP))
    - AUC-ROC (independiente del umbral)
    - F1-Score y Exactitud (como referencia secundaria)
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64).ravel()
    y_prob_arr = np.asarray(y_prob, dtype=np.float64).ravel()
    y_pred_arr = (y_prob_arr >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    auc_val = float(roc_auc_score(y_true_arr, y_prob_arr))
    f1_val = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))
    acc_val = float(accuracy_score(y_true_arr, y_pred_arr))

    return {
        "threshold": float(threshold),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "auc": auc_val,
        "f1": f1_val,
        "accuracy": acc_val,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def upsert_experiment_runs(
    existing_runs: pd.DataFrame,
    new_runs: List[Dict[str, object]],
) -> pd.DataFrame:
    """
    Inserta o actualiza corridas por semilla de forma idempotente (evita filas duplicadas
    si una celda del cuaderno se re-ejecuta).
    """
    new_df = pd.DataFrame(new_runs)
    if existing_runs is None or existing_runs.empty:
        return new_df.reset_index(drop=True)

    models_to_replace = set(new_df["model_name"].unique())
    filtered = existing_runs[~existing_runs["model_name"].isin(models_to_replace)].copy()
    combined = pd.concat([filtered, new_df], ignore_index=True)
    return combined.sort_values(by=["stage_order", "seed", "split"]).reset_index(drop=True)


def build_master_experiment_table(
    runs_df: pd.DataFrame,
    target_split: str = "test",
) -> pd.DataFrame:
    """
    Construye la Tabla Maestra de Experimentos agregando las 3 semillas como 'media ± std'
    sobre la partición indicada ('val' o 'test').
    """
    sub = runs_df[runs_df["split"] == target_split].copy()
    rows: List[Dict[str, object]] = []

    grouped = sub.sort_values("stage_order").groupby(
        ["stage_order", "stage", "model_name"], sort=False
    )
    for (_, stage_label, model_name), grp in grouped:
        row: Dict[str, object] = {
            "Etapa": stage_label,
            "Modelo": model_name,
            "Partición": target_split,
            "Semillas (n)": len(grp),
        }
        for col in METRIC_COLUMNS:
            mean_v = float(grp[col].mean())
            std_v = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
            row[PRETTY_METRIC_NAMES[col]] = f"{mean_v:.4f} ± {std_v:.4f}"
            row[f"{col}_mean"] = round(mean_v, 6)
            row[f"{col}_std"] = round(std_v, 6)
        rows.append(row)

    return pd.DataFrame(rows)


def export_experiment_tables(
    runs_df: pd.DataFrame,
    tables_dir: Path,
) -> Dict[str, pd.DataFrame]:
    """Guarda el detalle por semilla y la Tabla Maestra agregada (val y test) en CSV y Markdown."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    runs_df.to_csv(tables_dir / "experimentos_por_semilla.csv", index=False)

    master_val = build_master_experiment_table(runs_df, target_split="val")
    master_test = build_master_experiment_table(runs_df, target_split="test")

    master_all = pd.concat([master_val, master_test], ignore_index=True)
    master_all.to_csv(tables_dir / "resultados_experimentos.csv", index=False)

    display_cols = [
        "Etapa",
        "Modelo",
        "Semillas (n)",
        "Sensibilidad",
        "Especificidad",
        "AUC-ROC",
        "F1-Score",
        "Exactitud (ref.)",
    ]
    def _safe_md(df_table: pd.DataFrame) -> str:
        try:
            return df_table.to_markdown(index=False)
        except Exception:
            return df_table.to_string(index=False)

    md_lines = [
        "# Tabla Maestra de Experimentos (Media ± Desviación Estándar — 3 Semillas)\n",
        "## Evaluación en Conjunto de Prueba Oficial (`test`)\n",
        _safe_md(master_test[display_cols]),
        "\n## Evaluación en Conjunto de Validación Sin Fuga (`val`)\n",
        _safe_md(master_val[display_cols]),
        "",
    ]
    (tables_dir / "tabla_maestra_experimentos.md").write_text("\n".join(md_lines), encoding="utf-8")

    return {"val": master_val, "test": master_test}
