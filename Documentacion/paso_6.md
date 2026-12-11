# Paso 6: Umbral de Decisión, Análisis de Errores y Visualización Grad-CAM

**Estado actual:** Terminado  
**Archivos implementados:** [`notebooks/pneumonia_xray_colab.ipynb`](../notebooks/pneumonia_xray_colab.ipynb) y [`src/gradcam_analysis.py`](../src/gradcam_analysis.py)

---

## 1. ¿Qué se debe hacer?
Realizar la evaluación clínica e interpretabilidad profunda del modelo final (*Etapa 5 del método común*):
1. Analizar y elegir el **umbral de decisión** óptimo en validación (no quedarse ciegamente en `0.5`).
2. Ejecutar un **análisis cuantitativo y cualitativo de errores** (Falsos Positivos y Falsos Negativos).
3. Generar e **interpretar** mapas de calor **Grad-CAM tanto en aciertos como en errores**, discutiendo límites y sesgos del modelo.

---

## 2. ¿Cómo se debe hacer?
1. **Discusión y ajuste del umbral de decisión (exigido explícitamente en la guía):**
   * Graficar la curva **ROC** y la curva **Sensibilidad vs. Especificidad** para distintos umbrales $\tau \in [0.1, 0.9]$ usando **únicamente el conjunto `val`**.
   * Explicar el compromiso clínico: en tamizaje médico (*screening*), un **Falso Negativo** (enviar a casa a un niño con neumonía) es mucho más grave que un **Falso Positivo** (pedir revisión médica adicional), pero bajar demasiado el umbral desploma la Especificidad.
   * Seleccionar un umbral fundamentado en `val` (ej. Índice de Youden $J = \text{Sensibilidad} + \text{Especificidad} - 1$ o fijar Sensibilidad $\ge 0.95$) y reportar su desempeño final en `test` frente al umbral estándar `0.5`.
2. **Análisis de errores:**
   * Mostrar la Matriz de Confusión en `test`.
   * Extraer e inspeccionar visualmente ejemplos concretos de **Falsos Positivos (FP)** y **Falsos Negativos (FN)** (ej. radiografías con baja exposición, neumonías virales sutiles o pacientes pediátricos rotados).
3. **Interpretabilidad con `Grad-CAM` (Selvaraju et al., 2017):**
   * Conectar `Grad-CAM` a la última capa convolucional de `MobileNetV2` (`model.features[-1]`).
   * Generar una figura comparativa de 4 paneles obligatorios:
     1. **Verdadero Positivo (TP):** Verificar si el mapa de calor ilumina las opacidades dentro de los campos pulmonares.
     2. **Verdadero Negativo (TN):** Observar qué regiones evalúa para descartar neumonía.
     3. **Falso Positivo (FP) y Falso Negativo (FN):** Mostrar exactamente qué confundió a la red.
   * **Redactar interpretación crítica (sesgos / *shortcut learning*):** Revisar si en algunos casos la red mira fuera de los pulmones (clavículas, diafragma, bordes negros de la placa o marcas hospitalarias "R"/"L") y discutir que el dataset solo incluye pacientes pediátricos (1 a 5 años) de un único hospital en Guangzhou, por lo que **no generaliza directamente a adultos**.

---

## 3. ¿Para qué se debe hacer?
* Asegura el **15 % de "Interpretación"** y completa el **25 % de "Evaluación"** de la rúbrica.
* Recuerda la advertencia de la rúbrica: *"Visualiza sin interpretar"* cae en nivel *"En proceso"*. Discutir qué mira el modelo, el umbral clínico y los sesgos demográficos/técnicos lleva directo al nivel **"Logrado"**.
