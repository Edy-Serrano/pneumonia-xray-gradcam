# pneumonia-xray-gradcam

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Edy-Serrano/pneumonia-xray-gradcam/blob/main/notebooks/pneumonia_xray_colab.ipynb)

Detección de neumonía en radiografías de tórax mediante evaluación progresiva de Deep Learning (`MobileNetV2` + `Grad-CAM`) — **CC0D1 Deep Learning en Visión Artificial (UNI)**.

---

## Plan Maestro del Proyecto Integrador

* **Tema seleccionado:** Dominio 2 — Imágenes médicas (Clasificación de radiografías de tórax: `NORMAL` vs. `PNEUMONIA`)
* **Dataset seleccionado:** [Chest X-Ray Images (Pneumonia) — Kermany et al. (2018)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (DOI primario: `10.17632/rscbjbr9sj.3`)
* **Arquitectura de llegada:** `MobileNetV2` (*Transfer Learning*) + `Grad-CAM` + Despliegue Web en línea
* **Cuaderno Maestro Reproducible (Google Colab):** [`notebooks/pneumonia_xray_colab.ipynb`](./notebooks/pneumonia_xray_colab.ipynb)

---

## Estructura del Repositorio

```text
pneumonia-xray-gradcam/
├── README.md                                 # Portada, enlaces y tabla de progreso del proyecto
├── requirements.txt                          # Dependencias reproducibles (Colab / Local)
├── Documentacion/                            # Guías paso_1..9.md, rúbrica oficial y entregables.md
├── notebooks/
│   └── pneumonia_xray_colab.ipynb            # Cuaderno Maestro Reproducible (ejecutable de inicio a fin en Colab)
├── src/
│   ├── data_utils.py                         # Semillas, auditoría SHA-256 y partición sin fuga por paciente
│   ├── evaluation.py                         # Métricas clínicas (Sensibilidad, Especificidad, AUC) y Tabla Maestra
│   ├── baseline_mlp.py                       # Etapa 2: Regresión Logística y MLP con Early Stopping (3 semillas)
│   ├── custom_cnn.py                         # Etapa 3: CNN propia diseñada y entrenada desde cero (3 semillas)
│   ├── transfer_mobilenet.py                 # Etapa 4: Augmentation clínico y Transfer Learning con MobileNetV2
│   └── gradcam_analysis.py                   # Etapa 5: Calibración de umbral clínico, análisis de errores y Grad-CAM
├── outputs/
│   ├── splits/                               # Manifiesto CSV y auditoría JSON de particiones train/val/test
│   ├── figures/                              # Figuras EDA, curvas ROC, matrices de confusión y Grad-CAM
│   ├── tables/                               # Tabla Maestra de Experimentos (3 semillas: 42, 123, 999)
│   └── models/                               # Pesos exportados del mejor modelo para despliegue
└── app/                                      # Aplicación web interactiva para despliegue en línea (Paso 7)
```

---

## Tabla de Seguimiento de Pasos

| Paso | Descripción breve | Detalle | Estado |
| :--- | :--- | :--- | :--- |
<<<<<<< HEAD
| **Paso 1** | Elegir tema, seleccionar dataset oficial y definir formalmente $T$, $E$ y $P$ (Mitchell, 1997). | [paso_1.md](./Documentacion/paso_1.md) | Terminado |
| **Paso 2** | Configurar entorno reproducible (3 semillas), descargar datos y crear particiones sin fuga por paciente. | [paso_2.md](./Documentacion/paso_2.md) | Terminado |
| **Paso 3** | Implementar Línea Base Clásica (Regresión Logística) y MLP, e iniciar la Tabla Maestra de Experimentos. | [paso_3.md](./Documentacion/paso_3.md) | Terminado |
| **Paso 4** | Diseñar y entrenar una CNN propia desde cero (*from scratch*) con manejo de desbalance de clases. | [paso_4.md](./Documentacion/paso_4.md) | Terminado |
| **Paso 5** | Implementar *Image Augmentation* clínico y *Transfer Learning* con `MobileNetV2`, y exportar el mejor modelo. | [paso_5.md](./Documentacion/paso_5.md) | Terminado |
| **Paso 6** | Evaluar umbral de decisión clínico, realizar análisis de errores y generar visualizaciones `Grad-CAM`. | [paso_6.md](./Documentacion/paso_6.md) | Terminado |
| **Paso 7** | Construir y desplegar en línea la aplicación web interactiva (predicción + umbral + `Grad-CAM` en vivo). | [paso_7.md](./Documentacion/paso_7.md) | Aún falta |
| **Paso 8** | Redactar el reporte tipo artículo corto (máx. 10 págs., APA 7, declaración IA) y armar presentación de 12 min. | [paso_8.md](./Documentacion/paso_8.md) | Aún falta |
| **Paso 9** | Evaluar y auditar que todo el proyecto cumpla al 100 % la rúbrica de sustentación y los entregables. | [paso_9.md](./Documentacion/paso_9.md) | Aún falta |
=======
| **Paso 1** | Elegir tema, seleccionar dataset oficial y definir formalmente $T$, $E$ y $P$ (Mitchell, 1997). | [paso_1.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_1.md) | Terminado |
| **Paso 2** | Configurar entorno reproducible (3 semillas), descargar datos y crear particiones sin fuga por paciente. | [paso_2.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_2.md) | Aún falta |
| **Paso 3** | Implementar Línea Base Clásica (Regresión Logística) y MLP, e iniciar la Tabla Maestra de Experimentos. | [paso_3.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_3.md) | Aún falta |
| **Paso 4** | Diseñar y entrenar una CNN propia desde cero (*from scratch*) con manejo de desbalance de clases. | [paso_4.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_4.md) | Aún falta |
| **Paso 5** | Implementar *Image Augmentation* clínico y *Transfer Learning* con `MobileNetV2`, y exportar el mejor modelo. | [paso_5.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_5.md) | Aún falta |
| **Paso 6** | Evaluar umbral de decisión clínico, realizar análisis de errores y generar visualizaciones `Grad-CAM`. | [paso_6.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_6.md) | Aún falta |
| **Paso 7** | Construir y desplegar en línea la aplicación web interactiva (predicción + umbral + `Grad-CAM` en vivo). | [paso_7.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_7.md) | Aún falta |
| **Paso 8** | Redactar el reporte tipo artículo corto (máx. 10 págs., APA 7, declaración IA) y armar presentación de 12 min. | [paso_8.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_8.md) | Aún falta |
| **Paso 9** | Evaluar y auditar que todo el proyecto cumpla al 100 % la rúbrica de sustentación y los entregables. | [paso_9.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_9.md) | Aún falta |
>>>>>>> 9bd4008e4d397c28c903c1e89bdc1a043b3d9854

---

## Entregables Finales Requeridos
1. **Reporte final** (formato artículo corto, máx. 10 páginas) + **Cuaderno reproducible** (`.ipynb`).
2. **Link del dataset** público empleado: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
3. **Link de despliegue en línea** funcional de la demostración interactiva *(pendiente — Paso 7)*.
