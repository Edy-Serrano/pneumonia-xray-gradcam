# Paso 9: Auditoría Final contra la Rúbrica y Verificación de Entregables

**Estado actual:** Terminado — Auditoría técnica y documental completada al 100 % (solo verificar en incógnito los enlaces públicos y ensayar la exposición oral de 12 min antes de sustentar)

---

## 1. ¿Qué se debe hacer?
Ejecutar una revisión integral de calidad antes de enviar el proyecto para comprobar que el cuaderno, la aplicación desplegada y el reporte cumplan sin omisiones todos los criterios del nivel **"Logrado" (100 %)** de la rúbrica oficial y los requisitos de [entregables.md](./entregables.md).

---

## 2. Resultado de la Auditoría sobre los Artefactos Terminados

### A. Auditoría por Criterio de la Rúbrica (Sustentación)
- [x] **1. Planteamiento y datos (15 %):**
  - $T$, $E$ y $P$ declarados formalmente (Mitchell, 1997) en la celda 0 de [`notebooks/pneumonia_xray_colab.ipynb`](../notebooks/pneumonia_xray_colab.ipynb), Sección 1 de [`informe/informe.pdf`](../informe/informe.pdf) y Lámina 2 de [`presentacion/presentacion.pdf`](../presentacion/presentacion.pdf).
  - Verificación explícita por código (`assert`) en la celda 6 y re-auditada independientemente sobre [`outputs/splits/splits_manifest.csv`](../outputs/splits/splits_manifest.csv): `5,830` imágenes (`4,468 train`, `738 val`, `624 test`), **0** intersección de pacientes, **0** colisiones SHA-256 y **0** rutas repetidas entre particiones.
  - Dataset (Kermany et al., 2018a, 2018b; Mooney, 2018), artículos base y modelos preentrenados (`MobileNetV2`, `Grad-CAM`, `ImageNet`, `PyTorch`, `scikit-learn`, `Streamlit`, `Gradio`) citados en formato **APA 7.ª edición**.
- [x] **2. Método (25 %):**
  - Se recorrieron en orden las 5 etapas obligatorias: 1. Datos sin fuga → 2A/2B. Regresión Logística y MLP → 3. CNN propia desde cero → 4A/4B/4C. *Augmentation* anatómico y `MobileNetV2` (congelada + *fine-tuning*) → 5. Calibración de umbral y `Grad-CAM`.
  - Cada salto está justificado cuantitativamente en el cuaderno, en el informe (Secciones 3–4) y en la presentación (Lámina 4).
- [x] **3. Evaluación (25 %):**
  - Todos los modelos comparados en una única **Tabla Maestra** ([`outputs/tables/tabla_maestra_experimentos.md`](../outputs/tables/tabla_maestra_experimentos.md), Tabla 2 del informe y Lámina 5 de la presentación) sobre las mismas particiones.
  - Reporte completo de **Sensibilidad, Especificidad, AUC-ROC y $F_1$** (Exactitud solo como referencia) con **3 semillas independientes** (`42`, `123`, `999`; `42` corridas verificadas en [`experimentos_por_semilla.csv`](../outputs/tables/experimentos_por_semilla.csv)).
  - Calibración de 3 umbrales (`0.50`, Youden `0.74`, tamizaje `0.94`) elegidos **exclusivamente en `val`** y análisis cuantitativo de errores en `test` (`79 FP`, `2 FN`: 1 bacteriana y 1 viral).
- [x] **4. Interpretación (15 %):**
  - Mapas `Grad-CAM` (`features[18]`, $7\times7$) generados tanto en **aciertos** (`TP`, `TN`) como en **errores** (`FP`, `FN`).
  - Interpretación crítica escrita sobre *qué mira la red*, auditoría de ventana central, hipótesis de *shortcut learning* (Reg. Log. con AUC `val` = 0.991), brecha `val` vs. `test` y límites clínicos del dataset pediátrico (1–5 años, un solo hospital).
- [x] **5. Reproducibilidad y comunicación (20 %):**
  - Cuaderno [`notebooks/pneumonia_xray_colab.ipynb`](../notebooks/pneumonia_xray_colab.ipynb) ejecutado limpio de inicio a fin (celdas `1` a `13`, `0` errores, descarga automática vía `kagglehub`, `0` rutas locales fijas).
  - Informe [`informe/informe.pdf`](../informe/informe.pdf) compilado en **8 páginas** (≤ 10 páginas estrictas), sin marcadores pendientes, con **Declaración de uso de IA** completa al final.
  - Diapositivas [`presentacion/presentacion.pdf`](../presentacion/presentacion.pdf) (11 láminas) y guion cronometrado de 12 minutos ([`presentacion/guion_exposicion_12min.md`](../presentacion/guion_exposicion_12min.md)) con banco de preguntas del jurado listos.
  - [ ] *Acción humana previa a la sustentación:* ensayo oral cronometrado de 12 min y repaso del cuaderno entre los integrantes.

### B. Verificación de [entregables.md](./entregables.md)
- [x] **Reporte PDF** ([`informe/informe.pdf`](../informe/informe.pdf)) compilado (8 páginas), verificado visualmente y sin pendientes.
- [x] **Cuaderno reproducible** ([`notebooks/pneumonia_xray_colab.ipynb`](../notebooks/pneumonia_xray_colab.ipynb)) y **pesos exportados** (`best_mobilenetv2.pt` idéntico por SHA-256 en `outputs/models/` y `app/`) + 4 ejemplos de `test` verificados.
- [x] **Link del dataset** incluido en README, cuaderno, informe y entregables: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia (DOI primario: `10.17632/rscbjbr9sj.3`).
- [x] **Link de despliegue en línea** (Streamlit Community Cloud) integrado en todo el proyecto: https://pneumonia-xray-gradcam-h9x2fvux5sth6uckau5uft.streamlit.app/ (aviso de uso estrictamente académico verificado en código).
- [ ] *Acción humana en ventana de incógnito:* abrir ambos enlaces (Kaggle y Streamlit) sin sesión iniciada justo antes de enviar para confirmar disponibilidad en vivo.

---

## 3. ¿Para qué se debe hacer?
* Evita perder puntos por descuidos formales de última hora (rutas locales que fallan al reejecutar el cuaderno, enlaces caídos, exceso de páginas o falta de la declaración de IA) y asegura alcanzar el nivel **"Logrado"** en el 100 % de la rúbrica.
