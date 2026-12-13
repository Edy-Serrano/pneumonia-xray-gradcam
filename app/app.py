"""
Demostración interactiva: clasificación NORMAL vs. PNEUMONIA en radiografías de tórax
pediátricas con MobileNetV2 (transfer learning) + Grad-CAM + umbral de decisión ajustable.

Proyecto integrador CC0D1 Deep Learning en Visión Artificial - UNI.
USO ESTRICTAMENTE ACADÉMICO: no constituye diagnóstico médico.

Ejecutar localmente:   python app.py
En Hugging Face Spaces: este archivo es el `app_file` (ver README.md de esta carpeta).
"""

from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

from gradcam import CLASS_NAMES, DEFAULT_THRESHOLD, analyze, decide, load_model, looks_like_color_photo

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", APP_DIR / "best_mobilenetv2.pt"))
EXAMPLES_DIR = APP_DIR / "examples"
DEVICE = torch.device("cpu")  # el modelo pesa ~9 MB: la CPU basta y evita depender de GPU

DISCLAIMER = (
    "**Herramienta de uso estrictamente académico (curso CC0D1 - UNI); no constituye diagnóstico "
    "médico.** El modelo se entrenó solo con radiografías de tórax pediátricas (1 a 5 años) de un "
    "único hospital (Kermany et al., 2018) y no generaliza a adultos ni a otros centros."
)

# --- Carga del modelo (si falta el checkpoint, la app arranca y explica qué hacer) ---------------
MODEL, META, LOAD_ERROR = None, {}, None
try:
    MODEL, META = load_model(MODEL_PATH, DEVICE)
except Exception as exc:  # noqa: BLE001 - se muestra al usuario en la interfaz
    LOAD_ERROR = str(exc)

YOUDEN = META.get("youden_threshold") or 0.74
SCREENING = META.get("screening_threshold")

PRESETS = {f"Por defecto ({DEFAULT_THRESHOLD:.2f})": DEFAULT_THRESHOLD, f"Youden en val ({YOUDEN:.2f})": YOUDEN}
if SCREENING:
    PRESETS[f"Tamizaje, sensibilidad alta en val ({SCREENING:.2f})"] = SCREENING
INITIAL_PRESET = f"Youden en val ({YOUDEN:.2f})"


def _cache_key(image: Image.Image) -> int:
    return hash(image.tobytes()) ^ hash(image.size)


_CACHE_MAX = 8
_CACHE: OrderedDict[int, dict] = OrderedDict()


def _get_analysis(image: Image.Image) -> dict:
    key = _cache_key(image)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    res = analyze(MODEL, image, DEVICE)
    _CACHE[key] = res
    if len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return res


def predict(image: Image.Image | None, threshold: float):
    if LOAD_ERROR:
        raise gr.Error(LOAD_ERROR)
    if image is None:
        return (None, None, "*Sube una radiografía de tórax (.jpeg / .png) o elige un ejemplo.*")

    # Mover el deslizador no recalcula la red: se reutiliza el análisis en caché LRU por imagen.
    res = _get_analysis(image)

    score = res["score"]
    label = decide(score, threshold)
    # Se explica la decisión tomada con el umbral activo (evidencia hacia la clase predicha).
    overlay = res["overlay_pneumonia"] if label == "PNEUMONIA" else res["overlay_normal"]
    explained = f"evidencia hacia {label}"

    lines = [
        f"## Resultado: **{label}**",
        f"Puntuación del modelo para neumonía: **{score:.3f}** (salida sigmoide, *no es una probabilidad calibrada*)",
        "",
        f"Umbral activo: **{threshold:.2f}**  ->  {score:.3f} {'>=' if score >= threshold else '<'} {threshold:.2f}",
        "",
        "| Criterio de umbral | Umbral | Decisión |",
        "|---|---|---|",
    ]
    for name, thr in PRESETS.items():
        lines.append(f"| {name} | {thr:.2f} | {decide(score, thr)} |")
    if looks_like_color_photo(image):
        lines += ["", "> Aviso: la imagen parece a color. El modelo espera una radiografía en escala de grises; "
                      "el resultado puede no tener sentido."]
    lines += [
        "",
        f"*Mapa Grad-CAM: {explained}. Está normalizado por imagen (muestra **dónde** mira el modelo, no cuánta "
        "evidencia hay) y su resolución es de 7x7, por lo que es aproximado. Que se ilumine una zona no prueba que "
        "el modelo use criterios clínicos.*",
    ]
    return (res["base_rgb"], overlay, "\n".join(lines))


def apply_preset(name: str) -> float:
    return PRESETS[name]


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Neumonía en radiografías de tórax - MobileNetV2 + Grad-CAM") as demo:
        gr.Markdown("# Detección de neumonía en radiografías de tórax pediátricas\n"
                    "MobileNetV2 (transfer learning) + Grad-CAM · CC0D1 Deep Learning en Visión Artificial · UNI")
        gr.Markdown(DISCLAIMER)
        if LOAD_ERROR:
            gr.Markdown(f"**El modelo no se pudo cargar:** {LOAD_ERROR}")

        with gr.Row():
            with gr.Column(scale=1):
                image_in = gr.Image(type="pil", label="Radiografía de tórax (.jpeg / .png)", height=360)
                preset = gr.Radio(list(PRESETS), value=INITIAL_PRESET, label="Umbral predefinido (elegido solo con val)")
                threshold = gr.Slider(0.05, 0.99, value=PRESETS[INITIAL_PRESET], step=0.01,
                                      label="Umbral de decisión (puntuación >= umbral -> PNEUMONIA)")
                run = gr.Button("Analizar", variant="primary")
                example_files = sorted(p for p in EXAMPLES_DIR.glob("*") if p.suffix.lower() in {".jpeg", ".jpg", ".png"}) \
                    if EXAMPLES_DIR.is_dir() else []
                if example_files:
                    gr.Examples([[str(p)] for p in example_files], inputs=[image_in], label="Ejemplos del conjunto test")
            with gr.Column(scale=2):
                with gr.Row():
                    original_out = gr.Image(label="Radiografía (224x224, escala de grises)", height=300)
                    gradcam_out = gr.Image(label="Grad-CAM (superposición)", height=300)
                text_out = gr.Markdown()

        preset.change(apply_preset, preset, threshold).then(
            predict, [image_in, threshold], [original_out, gradcam_out, text_out]
        )
        run.click(predict, [image_in, threshold], [original_out, gradcam_out, text_out])
        image_in.change(predict, [image_in, threshold], [original_out, gradcam_out, text_out])
        threshold.release(predict, [image_in, threshold], [original_out, gradcam_out, text_out])

        gr.Markdown(
            "**Datos:** Kermany, D. S. et al. (2018), *Cell*, 172(5), 1122-1131 · "
            "[Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) · "
            "DOI 10.17632/rscbjbr9sj.3. **Modelo:** MobileNetV2 (Sandler et al., 2018). "
            "**Interpretabilidad:** Grad-CAM (Selvaraju et al., 2017).\n\n" + DISCLAIMER
        )
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
