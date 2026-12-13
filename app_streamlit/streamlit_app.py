"""
Demostración (Streamlit) de clasificación NORMAL vs. PNEUMONIA en radiografías de tórax
pediátricas con MobileNetV2 + Grad-CAM + umbral ajustable.

Proyecto integrador CC0D1 Deep Learning en Visión Artificial - UNI.
USO ESTRICTAMENTE ACADÉMICO: no constituye diagnóstico médico.

Reutiliza el núcleo de inferencia de ../app/gradcam.py y el modelo ../app/best_mobilenetv2.pt.
Local:  streamlit run app_streamlit/streamlit_app.py
Nube:   Streamlit Community Cloud -> archivo principal app_streamlit/streamlit_app.py
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "app"
sys.path.insert(0, str(APP_DIR))

from gradcam import DEFAULT_THRESHOLD, analyze, decide, load_model, looks_like_color_photo  # noqa: E402

MODEL_PATH = Path(os.environ.get("MODEL_PATH", APP_DIR / "best_mobilenetv2.pt"))
EXAMPLES_DIR = APP_DIR / "examples"
DEVICE = torch.device("cpu")

DISCLAIMER = (
    "**Herramienta de uso estrictamente académico (curso CC0D1 - UNI); no constituye diagnóstico "
    "médico.** El modelo se entrenó solo con radiografías de tórax pediátricas (1 a 5 años) de un "
    "único hospital (Kermany et al., 2018) y no generaliza a adultos ni a otros centros."
)

st.set_page_config(page_title="Neumonía en radiografías - MobileNetV2 + Grad-CAM", page_icon="🫁", layout="wide")


@st.cache_resource(show_spinner="Cargando modelo...")
def get_model():
    return load_model(MODEL_PATH, DEVICE)


@st.cache_data(show_spinner="Analizando imagen...", max_entries=16)
def run_analysis(image_bytes: bytes):
    """Una sola pasada de la red por imagen; mover el umbral no la repite."""
    model, _ = get_model()
    pil = Image.open(io.BytesIO(image_bytes))
    pil.load()
    res = analyze(model, pil, DEVICE)
    res["color_warning"] = looks_like_color_photo(pil)
    return res


st.title("Detección de neumonía en radiografías de tórax pediátricas")
st.caption("MobileNetV2 (transfer learning) + Grad-CAM · CC0D1 Deep Learning en Visión Artificial · UNI")
st.markdown(DISCLAIMER)

try:
    _, meta = get_model()
except Exception as exc:  # noqa: BLE001 - se muestra al usuario
    st.error(f"El modelo no se pudo cargar: {exc}")
    st.stop()

youden = meta.get("youden_threshold") or 0.74
screening = meta.get("screening_threshold")
presets = {f"Por defecto ({DEFAULT_THRESHOLD:.2f})": DEFAULT_THRESHOLD, f"Youden en val ({youden:.2f})": float(youden)}
if screening:
    presets[f"Tamizaje, sensibilidad alta en val ({screening:.2f})"] = float(screening)
preset_names = list(presets)

if "thr" not in st.session_state:
    st.session_state["thr"] = float(youden)


def _on_preset():
    st.session_state["thr"] = presets[st.session_state["preset"]]


left, right = st.columns([1, 2])
with left:
    uploaded = st.file_uploader("Radiografía de tórax (.jpeg / .png)", type=["jpg", "jpeg", "png"])
    examples = sorted(p for p in EXAMPLES_DIR.glob("*") if p.suffix.lower() in {".jpeg", ".jpg", ".png"}) if EXAMPLES_DIR.is_dir() else []
    example = st.selectbox("...o un ejemplo del conjunto test", ["(ninguno)"] + [p.name for p in examples])
    st.radio("Umbral predefinido (elegido solo con val)", preset_names, index=1, key="preset", on_change=_on_preset)
    st.slider("Umbral de decisión (puntuación >= umbral → PNEUMONIA)", 0.05, 0.99, step=0.01, key="thr")

image_bytes = None
if uploaded is not None:
    image_bytes = uploaded.getvalue()
elif example != "(ninguno)":
    image_bytes = (EXAMPLES_DIR / example).read_bytes()

with right:
    if image_bytes is None:
        st.info("Sube una radiografía de tórax o elige un ejemplo para empezar.")
    else:
        try:
            res = run_analysis(image_bytes)
        except Exception:  # noqa: BLE001
            st.error("No se pudo leer la imagen. Usa un archivo .jpeg o .png válido.")
            st.stop()
        thr = st.session_state["thr"]
        score = res["score"]
        label = decide(score, thr)
        overlay = res["overlay_pneumonia"] if label == "PNEUMONIA" else res["overlay_normal"]

        c1, c2 = st.columns(2)
        c1.image(res["base_rgb"], caption="Radiografía (224x224, escala de grises)", clamp=True, width="stretch")
        c2.image(overlay, caption=f"Grad-CAM (evidencia hacia {label})", clamp=True, width="stretch")

        st.subheader(f"Resultado: {label}")
        st.markdown(
            f"Puntuación del modelo para neumonía: **{score:.3f}** (salida sigmoide, *no es una probabilidad calibrada*)\n\n"
            f"Umbral activo: **{thr:.2f}** → {score:.3f} {'>=' if score >= thr else '<'} {thr:.2f}"
        )
        st.table({"Criterio de umbral": list(presets), "Umbral": [f"{v:.2f}" for v in presets.values()],
                  "Decisión": [decide(score, v) for v in presets.values()]})
        if res["color_warning"]:
            st.warning("La imagen parece a color. El modelo espera una radiografía en escala de grises; el resultado puede no tener sentido.")
        st.caption(
            "Grad-CAM está normalizado por imagen (muestra **dónde** mira el modelo, no cuánta evidencia hay) y su "
            "resolución es de 7x7, por lo que es aproximado. Que se ilumine una zona no prueba que el modelo use criterios clínicos."
        )

st.divider()
st.caption(
    "Datos: Kermany, D. S. et al. (2018), Cell, 172(5), 1122-1131 · DOI 10.17632/rscbjbr9sj.3. "
    "Modelo: MobileNetV2 (Sandler et al., 2018). Interpretabilidad: Grad-CAM (Selvaraju et al., 2017)."
)
st.markdown(DISCLAIMER)
