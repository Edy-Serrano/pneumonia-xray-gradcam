---
title: Neumonía en radiografías de tórax - MobileNetV2 + Grad-CAM
emoji: 🫁
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: mit
short_description: Demo académica CC0D1 (UNI) con Grad-CAM y umbral ajustable
---

# App web - Paso 7 (CC0D1 Deep Learning en Visión Artificial, UNI)

> **Herramienta de uso estrictamente académico; no constituye diagnóstico médico.**
> Entrenada solo con radiografías pediátricas (1-5 años) de un hospital de Guangzhou
> (Kermany et al., 2018). No generaliza a adultos ni a otros centros.

Clasifica una radiografía de tórax como `NORMAL` o `PNEUMONIA` con MobileNetV2 (transfer
learning), muestra el mapa Grad-CAM de la clase decidida y permite mover el **umbral de
decisión**. Los tres umbrales predefinidos (0.50, Youden y tamizaje) se calibraron
**solo con el conjunto `val`** y salen del propio checkpoint.

## Contenido

| Archivo | Función |
|---|---|
| `app.py` | Interfaz Gradio (umbral, resultado, Grad-CAM, avisos) |
| `gradcam.py` | Modelo, preprocesamiento, Grad-CAM e inferencia (autocontenido, no importa `src/`) |
| `requirements.txt` | Dependencias (CPU) |
| `smoke_test.py` | Prueba de humo con pesos aleatorios |
| `make_examples_colab.py` | Celda de Colab que genera `examples/` y empaqueta el modelo |
| `best_mobilenetv2.pt` | Checkpoint entrenado y calibrado (~8.7 MB, incluido en `app/`) |
| `examples/` | 4 radiografías de test (1 TN, 1 FP, 1 TP, 1 FN, incluidas en `app/examples/`) |

## Pasos para dejarla funcionando

1. En Colab, con el cuaderno ya ejecutado, pega y ejecuta `make_examples_colab.py` en una celda
   y descarga `app_bundle.zip`.
2. Descomprímelo dentro de esta carpeta (`app/`): quedarán `best_mobilenetv2.pt` y `examples/`.
3. Prueba local (opcional): `pip install -r requirements.txt && python smoke_test.py && python app.py`.
4. Despliegue en Hugging Face Spaces (con tu cuenta): crea un Space con SDK **Gradio**, sube el
   **contenido** de `app/` (este README con su cabecera YAML debe quedar en la raíz del Space) y
   espera a que construya. El `.pt` pesa ~9 MB, así que cabe sin Git LFS especial.
5. Pega el enlace del Space en el reporte y en el README principal.

Si falta `best_mobilenetv2.pt`, la app arranca y muestra un mensaje explicando qué hacer.
Se puede apuntar a otra ruta con la variable de entorno `MODEL_PATH`.

## Qué significa lo que se ve

- **Puntuación:** salida sigmoide del modelo; *no está calibrada* como probabilidad.
- **Umbral:** puntuación ≥ umbral → `PNEUMONIA`. Bajarlo sube la sensibilidad y baja la
  especificidad; subirlo hace lo contrario. En test la especificidad fue claramente menor que en
  `val` (brecha documentada en el reporte), así que no debe leerse como rendimiento clínico.
- **Grad-CAM:** se normaliza por imagen y tiene resolución 7×7: indica dónde mira la red, no
  prueba que use criterios clínicos.

## Estado de verificación

- Probada localmente con el checkpoint real (`best_mobilenetv2.pt`) reproduciendo las puntuaciones del cuaderno en los 4 ejemplos de `examples/`, además de pasar `smoke_test.py`.
- El despliegue oficial en línea del proyecto corre en **Streamlit Community Cloud** (`app_streamlit/`): https://pneumonia-xray-gradcam-h9x2fvux5sth6uckau5uft.streamlit.app/. Esta carpeta `app/` queda lista como variante equivalente en Gradio / Hugging Face Spaces.
