# pneumonia-xray-gradcam
Detección de neumonía en radiografías de tórax mediante evaluación progresiva de Deep Learning (MobileNetV2 + Grad-CAM) — CC0D1 UNI. 

# Plan Maestro del Proyecto Integrador — Visión Artificial (CC0D1)

**Tema seleccionado:** Dominio 2 — Imágenes médicas (Clasificación de radiografías de tórax: `NORMAL` vs. `PNEUMONIA`)  
**Dataset seleccionado:** [Chest X-Ray Images (Pneumonia) — Kermany et al. (2018)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)  
**Arquitectura de llegada:** `MobileNetV2` (*Transfer Learning*) + `Grad-CAM` + Despliegue Web en línea

---

## Tabla de Seguimiento de Pasos

| Paso | Descripción breve | Detalle | Estado |
| :--- | :--- | :--- | :--- |
| **Paso 1** | Elegir tema, seleccionar dataset oficial y definir formalmente $T$, $E$ y $P$ (Mitchell, 1997). | [paso_1.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_1.md) | Terminado |
| **Paso 2** | Configurar entorno reproducible (3 semillas), descargar datos y crear particiones sin fuga por paciente. | [paso_2.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_2.md) | Aún falta |
| **Paso 3** | Implementar Línea Base Clásica (Regresión Logística) y MLP, e iniciar la Tabla Maestra de Experimentos. | [paso_3.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_3.md) | Aún falta |
| **Paso 4** | Diseñar y entrenar una CNN propia desde cero (*from scratch*) con manejo de desbalance de clases. | [paso_4.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_4.md) | Aún falta |
| **Paso 5** | Implementar *Image Augmentation* clínico y *Transfer Learning* con `MobileNetV2`, y exportar el mejor modelo. | [paso_5.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_5.md) | Aún falta |
| **Paso 6** | Evaluar umbral de decisión clínico, realizar análisis de errores y generar visualizaciones `Grad-CAM`. | [paso_6.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_6.md) | Aún falta |
| **Paso 7** | Construir y desplegar en línea la aplicación web interactiva (predicción + umbral + `Grad-CAM` en vivo). | [paso_7.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_7.md) | Aún falta |
| **Paso 8** | Redactar el reporte tipo artículo corto (máx. 10 págs., APA 7, declaración IA) y armar presentación de 12 min. | [paso_8.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_8.md) | Aún falta |
| **Paso 9** | Evaluar y auditar que todo el proyecto cumpla al 100 % la rúbrica de sustentación y los entregables. | [paso_9.md](https://github.com/Edy-Serrano/pneumonia-xray-gradcam/blob/main/Documentacion/paso_9.md) | Aún falta |

---

## Entregables Finales Requeridos
1. **Reporte final** (formato artículo corto, máx. 10 páginas) + **Cuaderno reproducible** (`.ipynb`).
2. **Link del dataset** público empleado.
3. **Link de despliegue en línea** funcional de la demostración interactiva.
