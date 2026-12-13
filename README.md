# pneumonia-xray-gradcam

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Edy-Serrano/pneumonia-xray-gradcam/blob/main/notebooks/pneumonia_xray_colab.ipynb)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pneumonia-xray-gradcam-h9x2fvux5sth6uckau5uft.streamlit.app/)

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
├── app/                                      # App web (Gradio, alternativa local) + modelo + ejemplos (Paso 7)
├── app_streamlit/                            # App web desplegada (Streamlit Community Cloud), reutiliza app/gradcam.py
├── informe/                                  # Informe científico en LaTeX (informe.tex, figuras/ e informe.pdf) (Paso 8)
└── presentacion/                             # Diapositivas Beamer (12 min) y guion de sustentación (Paso 8)
```

---

## Tabla de Seguimiento de Pasos

| Paso | Descripción breve | Detalle | Estado |
| :--- | :--- | :--- | :--- |
| **Paso 1** | Elegir tema, seleccionar dataset oficial y definir formalmente $T$, $E$ y $P$ (Mitchell, 1997). | [paso_1.md](./Documentacion/paso_1.md) | Terminado |
| **Paso 2** | Configurar entorno reproducible (3 semillas), descargar datos y crear particiones sin fuga por paciente. | [paso_2.md](./Documentacion/paso_2.md) | Terminado |
| **Paso 3** | Implementar Línea Base Clásica (Regresión Logística) y MLP, e iniciar la Tabla Maestra de Experimentos. | [paso_3.md](./Documentacion/paso_3.md) | Terminado |
| **Paso 4** | Diseñar y entrenar una CNN propia desde cero (*from scratch*) con manejo de desbalance de clases. | [paso_4.md](./Documentacion/paso_4.md) | Terminado |
| **Paso 5** | Implementar *Image Augmentation* clínico y *Transfer Learning* con `MobileNetV2`, y exportar el mejor modelo. | [paso_5.md](./Documentacion/paso_5.md) | Terminado |
| **Paso 6** | Evaluar umbral de decisión clínico, realizar análisis de errores y generar visualizaciones `Grad-CAM`. | [paso_6.md](./Documentacion/paso_6.md) | Terminado |
| **Paso 7** | Construir y desplegar en línea la aplicación web interactiva (predicción + umbral + `Grad-CAM` en vivo). | [paso_7.md](./Documentacion/paso_7.md) | Terminado ([Demo en vivo](https://pneumonia-xray-gradcam-h9x2fvux5sth6uckau5uft.streamlit.app/)) |
| **Paso 8** | Redactar el reporte tipo artículo corto (máx. 10 págs., APA 7, declaración IA) y armar presentación de 12 min. | [paso_8.md](./Documentacion/paso_8.md) | Terminado ([Informe PDF](./informe/informe.pdf) · [Diapositivas PDF](./presentacion/presentacion.pdf)) |
| **Paso 9** | Evaluar y auditar que todo el proyecto cumpla al 100 % la rúbrica de sustentación y los entregables. | [paso_9.md](./Documentacion/paso_9.md) | Terminado |

---

## Entregables Finales Requeridos
1. **Reporte final** (formato artículo corto, máx. 10 páginas) + **Cuaderno reproducible** (`.ipynb`).
2. **Link del dataset** público empleado: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
3. **Link de despliegue en línea** funcional de la demostración interactiva (Streamlit Community Cloud): https://pneumonia-xray-gradcam-h9x2fvux5sth6uckau5uft.streamlit.app/

---

## Resultados principales (conjunto `test` oficial, 624 imágenes, media ± desv. est. de 3 semillas)

| Modelo | Sensibilidad | Especificidad | AUC-ROC |
| :--- | :---: | :---: | :---: |
| Regresión Logística (64x64) | 0.9821 | 0.3889 | 0.9031 |
| MLP | 0.9846 ± 0.0068 | 0.4687 ± 0.0131 | 0.9082 ± 0.0180 |
| CNN propia | 0.9769 ± 0.0291 | 0.5684 ± 0.2015 | 0.9338 ± 0.0164 |
| CNN propia + augmentation | 0.9590 ± 0.0622 | 0.6325 ± 0.2150 | 0.9436 ± 0.0034 |
| MobileNetV2 congelada + aug. | 0.9427 ± 0.0155 | 0.8177 ± 0.0278 | 0.9617 ± 0.0000 |
| MobileNetV2 fine-tuning + aug. | 0.9940 ± 0.0059 | 0.6453 ± 0.0925 | 0.9754 ± 0.0059 |

Tabla completa (test y val, con F1 y exactitud): [`outputs/tables/tabla_maestra_experimentos.md`](./outputs/tables/tabla_maestra_experimentos.md).

**Limitación principal:** la especificidad en `test` (0.59-0.73 según el umbral) es mucho menor que en `val` (0.96-0.99). Los umbrales se calibraron solo con `val`. Ver el reporte para la discusión.

> Herramienta de uso estrictamente académico (curso CC0D1 - UNI); no constituye diagnóstico médico.

## Ejecutar la app localmente

### Versión desplegada (Streamlit)
```bash
pip install -r app_streamlit/requirements.txt
streamlit run app_streamlit/streamlit_app.py
```

### Versión alternativa (Gradio)
```bash
cd app
pip install -r requirements.txt
python app.py
```
