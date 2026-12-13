# Paso 7: Desarrollo y Despliegue en Línea de la Aplicación Web

**Estado actual:** En curso (app Gradio en `app/` y versión Streamlit en `app_streamlit/` listas y probadas localmente; falta desplegar y pegar el enlace)

---

## 1. ¿Qué se debe hacer?
Construir una aplicación web ligera e interactiva para demostrar el modelo final en tiempo real y desplegarla en un servidor gratuito en la nube para obtener el **"link de despliegue en línea"** exigido en `entregables.md` y la demostración de la sustentación.

---

## 2. ¿Cómo se debe hacer?
1. **Estructura de la carpeta de despliegue (`app/`):**
   * `app.py`: Interfaz web construida con **Gradio** (o **Streamlit**).
   * `best_mobilenetv2.pt` (u `.onnx`): Pesos entrenados en el Paso 5.
   * `gradcam.py`: Función limpia que recibe una imagen PIL, calcula la probabilidad y devuelve la imagen con el mapa de calor `Grad-CAM` superpuesto.
   * `examples/`: 4 radiografías reales tomadas del conjunto `test` (2 `NORMAL` y 2 `PNEUMONIA`, incluyendo algún caso retador) para probar en un solo clic durante la exposición.
   * `requirements.txt`: Dependencias mínimas (`torch` CPU, `torchvision`, `gradio` o `streamlit`, `pillow`, `numpy`, `matplotlib`) con versiones fijadas.
2. **Funcionalidades clave de la interfaz:**
   * Carga de imagen radiográfica (`.jpeg` / `.png`) + botones de ejemplos rápidos.
   * **Control deslizante (*Slider*) de Umbral de Decisión** (inicializado en el umbral óptimo hallado en el Paso 6, permitiendo moverlo entre `0.10` y `0.90` en vivo).
   * Salida visual doble: imagen original junto al **mapa de calor `Grad-CAM`**, probabilidad estimada de neumonía y etiqueta resultante según el umbral activo.
   * **Aviso ético visible (*Disclaimer*):** Nota clara indicando *"Herramienta de uso estrictamente académico (curso CC0D1 - UNI); no constituye diagnóstico médico"*, cumpliendo la advertencia de la sección 4 de la guía.
3. **Despliegue público gratuito:**
   * Subir la carpeta `app/` a **Hugging Face Spaces** (SDK Gradio o Streamlit, gratuito y sin tarjeta) o **Streamlit Community Cloud** conectado a GitHub.
   * Verificar que la URL pública cargue rápido y responda en menos de 2 segundos desde cualquier navegador en modo incógnito.

---

## 3. ¿Para qué se debe hacer?
* Cumple directamente el tercer punto obligatorio de [entregables.md](./entregables.md) (*"link de despliegue en linea"*).
* Garantiza una **demostración fluida y visualmente impactante** dentro de los **12 minutos** de la sustentación final (**50 % de la nota del proyecto**).
