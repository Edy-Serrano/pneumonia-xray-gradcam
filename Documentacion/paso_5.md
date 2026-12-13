# Paso 5: Image Augmentation y Transfer Learning con MobileNetV2

**Estado actual:** Terminado  
**Archivos implementados:** [`notebooks/pneumonia_xray_colab.ipynb`](../notebooks/pneumonia_xray_colab.ipynb) y [`src/transfer_mobilenet.py`](../src/transfer_mobilenet.py)

---

## 1. ¿Qué se debe hacer?
Aplicar técnicas de **aumento de datos (*Image Augmentation*) clínicamente válidas** y entrenar la arquitectura de llegada exigida por la guía: **`MobileNetV2` con *Transfer Learning*** (*Etapa 4 del método común / Avance 2*). Evaluar con las 3 semillas, completar la Tabla Maestra y exportar los pesos del mejor modelo para la aplicación web.

---

## 2. ¿Cómo se debe hacer?
1. **Diseñar *Image Augmentation* con sentido anatómico (solo en `train`):**
   * **Permitido:** Rotación leve (`±10°`), traslación/recorte escalado moderado (`90 %–100 %`) y variación suave de brillo/contraste (`±10 %`) para simular diferencias entre equipos de rayos X.
   * **Evitar y justificar en el informe:** No aplicar volteo vertical (*vertical flip*, un tórax invertido no existe en radiología estándar) ni volteo horizontal indiscriminado (altera la lateralidad anatómica del corazón — dextrocardia artificial — y las marcas "R"/"L").
2. **Aislar cambios en la Tabla Maestra (recomendado):**
   * Registrar `CNN propia + Augmentation` y luego `MobileNetV2 + Augmentation (Transfer Learning)` (o `MobileNetV2 congelada` → `MobileNetV2 con fine-tuning parcial`) para que **cada cambio esté justificado cuantitativamente**.
3. **Configurar `MobileNetV2` (`torchvision.models.mobilenet_v2` con pesos `IMAGENET1K_V1`):**
   * Normalizar entradas con media y desviación estándar de ImageNet (`224×224`, 3 canales).
   * Reemplazar `model.classifier` por `Dropout(0.3)` + `Linear(1280, 1)`.
   * **Fase A (Extracción):** Congelar `model.features` durante ~5 épocas (`lr=1e-3`) para estabilizar el clasificador nuevo.
   * **Fase B (*Fine-tuning*):** Descongelar los últimos bloques invertidos residuales de `model.features` con tasa de aprendizaje baja (`lr=1e-4`) y *Early Stopping* sobre `val` AUC.
4. **Evaluar con 3 semillas (`42, 123, 999`) y exportar modelo:**
   * Actualizar la Tabla Maestra comparando todas las etapas (Regresión Logística → MLP → CNN propia → MobileNetV2).
   * Guardar el mejor *checkpoint* (`best_mobilenetv2.pt` / `.onnx`) para usarlo en los Pasos 6 y 7.

---

## 3. ¿Para qué se debe hacer?
* Completa la ruta técnica obligatoria de la diapositiva 8 (`MobileNetV2 con transfer learning`, citando a *Sandler et al., 2018*, *Howard et al., 2017* y *Shorten & Khoshgoftaar, 2019*).
* Proporciona un modelo preciso y ultraligero (~14 MB) ideal para desplegar gratis en internet sin agotar memoria RAM ni CPU.
