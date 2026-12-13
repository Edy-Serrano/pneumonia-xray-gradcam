"""
Ejecutar en una celda de Google Colab DESPUES de correr todo el cuaderno
(necesita las variables `err_df` y `OUTPUTS_DIR` del cuaderno y el archivo del modelo).

Genera `app_bundle.zip` con:
  - examples/ : 4 radiografias del conjunto test (1 TN, 1 FP, 1 TP, 1 FN, elegidas por el
                umbral activo del cuaderno; NO se elige a mano para "lucirse").
  - best_mobilenetv2.pt : el checkpoint exportado (~9 MB).
Descomprimir el zip dentro de la carpeta `app/` del repositorio.

Las imagenes son de Kermany et al. (2018), licencia CC BY 4.0 (citar la fuente).
"""
import shutil
import zipfile
from pathlib import Path

import pandas as pd

BUNDLE_DIR = Path("/content/app_bundle")
EXAMPLES = BUNDLE_DIR / "examples"
shutil.rmtree(BUNDLE_DIR, ignore_errors=True)
EXAMPLES.mkdir(parents=True)

rows = []
for outcome in ["TN", "FP", "TP", "FN"]:
    sub = err_df[err_df["outcome"] == outcome]
    if sub.empty:
        print(f"Aviso: no hay casos {outcome}; se omite.")
        continue
    # Caso reproducible: el de mayor confianza para TP/FP, el de menor para TN/FN (como en la figura Grad-CAM).
    row = sub.sort_values("pred_prob", ascending=outcome in ("TN", "FN")).iloc[0]
    dst = EXAMPLES / f"{outcome}_{Path(row['filename']).stem}.jpeg"
    shutil.copy(row["filepath"], dst)
    rows.append({"ejemplo": dst.name, "outcome": outcome, "clase_real": row["class_name"],
                 "subtipo": row["subtype"], "puntuacion": round(float(row["pred_prob"]), 4)})

print(pd.DataFrame(rows).to_string(index=False))

ckpt = Path(OUTPUTS_DIR) / "models" / "best_mobilenetv2.pt"
shutil.copy(ckpt, BUNDLE_DIR / ckpt.name)

zip_path = Path("/content/app_bundle.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in BUNDLE_DIR.rglob("*"):
        if p.is_file():
            zf.write(p, p.relative_to(BUNDLE_DIR))
print(f"Listo: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")

# Descarga (el navegador pedira confirmacion):
# from google.colab import files; files.download(str(zip_path))
