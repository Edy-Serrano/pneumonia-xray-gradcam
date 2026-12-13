# Guion de Exposición y Demostración — 12 Minutos Exactos

**Proyecto:** Detección de neumonía en radiografías de tórax pediátricas (`MobileNetV2` + `Grad-CAM`)  
**Curso:** CC0D1 Deep Learning en Visión Artificial (UNI) · Docente: Ph.D. José Herrera  
**Expositores:** Germain Ronald Choquechambi Quispe y Edy Saul Serrano Arostegui  
**Material de apoyo:** [`presentacion.pdf`](./presentacion.pdf) + [Demo en vivo (Streamlit)](https://pneumonia-xray-gradcam-h9x2fvux5sth6uckau5uft.streamlit.app/)

---

## Reparto de Tiempos (12:00 minutos)

| Bloque | Tiempo | Diapositivas | Responsable sugerido | Objetivo central |
| :--- | :---: | :---: | :--- | :--- |
| **1. Problema, $T, E, P$ y partición sin fuga** | 0:00 – 3:00 (3 min) | 1, 2, 3 | Expositor 1 (Germain) | Mostrar rigor metodológico desde el dato y explicar el porqué de la partición sin fuga. |
| **2. Evolución de 5 etapas y Tabla Maestra (3 semillas)** | 3:00 – 6:30 (3.5 min) | 4, 5, 6 | Expositor 1 / 2 (transición en Slide 5) | Justificar cada salto con datos y explicar la dispersión entre semillas y el compromiso congelada vs. fine-tuning. |
| **3. Umbral clínico, errores, Grad-CAM y sesgos** | 6:30 – 9:30 (3 min) | 7, 8, 9 | Expositor 2 (Edy) | Destacar el hallazgo principal (brecha `val`–`test`), qué mira `Grad-CAM` y los posibles atajos/límites. |
| **4. Demostración en vivo (Streamlit)** | 9:30 – 11:15 (1.75 min) | 10 + Navegador | Expositor 2 (Edy) | Probar `TN`, `TP` y `FN`/`FP`, mover el umbral en vivo y enseñar el mapa `Grad-CAM`. |
| **5. Conclusiones y cierre** | 11:15 – 12:00 (0.75 min) | 11 | Expositor 1 (Germain) | Resumir hallazgos honestos y trabajo futuro. |

*(Si participa un tercer integrante, divide el bloque 2 solo para el Integrante 2: 3:00–7:00, y bloques 3–4 para el Integrante 3: 7:00–11:15).*

---

## Guion Detallado por Diapositiva

### Diapositiva 1 — Portada (0:00 – 0:30)
* Presentar título, integrantes y aclarar desde el inicio que el enfoque del proyecto no es "presumir 99 % de exactitud", sino auditar con honestidad hasta qué punto un modelo de visión artificial es confiable en imágenes médicas.

### Diapositiva 2 — Planteamiento formal $T, E, P$ (0:30 – 1:45)
* Enunciar formalmente $T$, $E$ y $P$ según **Mitchell (1997)**:
  * **$T$:** clasificar radiografías pediátricas AP en `NORMAL` (0) o `PNEUMONIA` (1).
  * **$E$:** 5,206 imágenes de desarrollo (4,468 `train`, 738 `val`) de **Kermany et al. (2018)**.
  * **$P$:** Sensibilidad, Especificidad, AUC-ROC y $F_1$ en el `test` oficial (624 placas), reportando **media ± desviación estándar de 3 semillas (`42, 123, 999`)**.
* Subrayar las dos advertencias del dominio: (1) el desbalance (74 % neumonía en desarrollo) hace insuficiente la exactitud, y (2) herramienta de **uso estrictamente académico**.

### Diapositiva 3 — Dataset y partición sin fuga (1:45 – 3:00)
* Explicar la decisión técnica clave: el `val` oficial de Kaggle solo tiene **16 imágenes**, inservible para *Early Stopping* y calibración de umbral.
* Protocolo aplicado: `test` oficial intacto (624 placas); unión de `train+val` y re-partición con `StratifiedGroupKFold (n_splits=7)` agrupando por `patient_id` extraído del nombre de archivo.
* Auditoría SHA-256: se eliminaron **26 duplicados exactos** en desarrollo y hubo **0 colisiones** con `test`, verificado con `assert` en código.
* Señalar honestamente el cambio de prevalencia: **74.2 %** neumonía en `train` vs. **62.5 %** en `test`.

### Diapositiva 4 — Ruta metodológica progresiva (3:00 – 4:15)
* Recorrer las 5 etapas en orden, enfatizando que **todas comparten las mismas particiones, las mismas 3 semillas y `pos_weight = 0.3478`** (calculado solo sobre `train`):
  * Línea base (Regresión Logística `64×64`) → MLP → CNN propia desde cero (`224×224`, ~97.8k parámetros) → *Image Augmentation* anatómico (rotación ±10°, traslación 5 %, escala 0.92–1.05, brillo/contraste ±10 %, **sin volteos** para no invertir corazón ni marcas R/L) → *Transfer Learning* con `MobileNetV2` (6 épocas congelada + fine-tuning de `features[14:]`).

### Diapositiva 5 — Tabla Maestra de Experimentos (4:15 – 5:45)
* Leer los 4 hallazgos clave directamente desde la tabla (en `test`, 3 semillas):
  1. **Línea base:** AUC 0.903, sensibilidad 0.982, pero especificidad de apenas **0.389** (y AUC `val` de 0.991).
  2. **CNN propia:** mejora AUC a 0.934 con 10.9× menos parámetros que el MLP, pero es inestable entre semillas (especificidad `0.568 ± 0.202`).
  3. **Augmentation:** pasa de `0.934 ± 0.016` a `0.944 ± 0.003` — mejora dentro del ruido; no afirmamos mejora concluyente.
  4. **Transfer Learning:** mejora más clara, pero con compromiso real: **congelada** logra mayor especificidad (`0.818`) y $F_1$ (`0.919`); **ajuste fino** logra mayor AUC (`0.975`) y sensibilidad (`0.994`), con menor especificidad (`0.645`).

### Diapositiva 6 — Curvas de MobileNetV2 (5:45 – 6:30)
* Mostrar cómo al descongelar `features[14:]` en la época 7 la AUC de validación salta de ~0.986 a **0.9994** en las 3 semillas, sin patrón clásico de sobreajuste en `val`.

### Diapositiva 7 — Umbral clínico y brecha `val` vs. `test` (6:30 – 7:45)
* Explicar que los tres umbrales ($\tau = 0.50$, Youden $\tau = 0.74$ y tamizaje $\tau = 0.94$) se eligieron **únicamente en `val`** sin mirar `test`.
* Mostrar el resultado en `test` (semilla 123): pasar de `0.50` a `0.74` reduce falsas alarmas de **95 a 79** subiendo FN solo de **1 a 2** (y a `0.94` baja FP a 64 con 3 FN).
* **Mensaje central:** la especificidad en `val` es **0.985**, mientras en `test` es **0.662**. Mover el umbral no cierra esa brecha; revela un cambio de distribución entre cohortes.

### Diapositiva 8 — Análisis de errores y Grad-CAM (7:45 – 8:45)
* Con $\tau = 0.74$: `TN = 155`, `FP = 79` (todas normales), `FN = 2` (1 bacteriana, 1 viral), `TP = 388`. El problema dominante son los falsos positivos, no las omisiones.
* Explicar los 4 paneles de `Grad-CAM` (`features[18]`, $7\times7$):
  * En **TP** mira un campo pulmonar; en **TN** mira zona cardiodiafragmática; en **FP** ($P=1.000$) ilumina fuertemente un hemitórax normal; en **FN** ($P=0.108$) mira cuello/abdomen y falla en localizar la opacidad.
* Aclarar con honestidad: la energía central (63.8 % TP vs. 49 % área) es una métrica débil porque no separa pulmón de mediastino.

### Diapositiva 9 — Atajos, sesgos y límites (8:45 – 9:30)
* Conectar el dato de la Etapa 2: que una regresión logística en `64×64` alcance **AUC `val` 0.991** sugiere posibles atajos de adquisición (*shortcut learning*, DeGrave et al., 2021).
* Recordar límites: cohorte pediátrica (1–5 años) de un solo hospital en Guangzhou, sin validación externa, salida sigmoide no calibrada, uso estrictamente académico.

### Diapositiva 10 — Demostración en vivo en Streamlit (9:30 – 11:15)
* Abrir la pestaña ya precargada en el navegador: `https://pneumonia-xray-gradcam-h9x2fvux5sth6uckau5uft.streamlit.app/`
* **Paso 1:** Señalar el aviso de uso académico visible arriba.
* **Paso 2:** Seleccionar `TN_IM-0103-0001.jpeg` → mostrar resultado `NORMAL` (`0.000`) y mapa `Grad-CAM`.
* **Paso 3:** Seleccionar `TP_person99_bacteria_473.jpeg` → mostrar resultado `PNEUMONIA` (`1.000`) y mapa `Grad-CAM`.
* **Paso 4:** Seleccionar `FN_person154_bacteria_728.jpeg` (`0.108`) y bajar el umbral a `0.10` con el slider → mostrar en tiempo real cómo cambia la decisión a `PNEUMONIA` y cómo el mapa `Grad-CAM` pasa de "evidencia hacia NORMAL" a "evidencia hacia PNEUMONIA" instantáneamente (sin recalcular el modelo).

### Diapositiva 11 — Conclusiones y cierre (11:15 – 12:00)
* Cerrar sintetizando los 3 aportes (progresión justa con 3 semillas, descubrimiento honesto de la brecha `val`–`test`, interpretabilidad + demo reproducible) y trabajo futuro.

---

## Banco Rápido de Preguntas del Jurado (Preparación de Sustentación)

1. **¿Por qué re-particionaron `train+val` si la diapositiva 8 decía "partición original"?**  
   Porque `val` original solo tenía 16 imágenes (8 por clase); calibrar un umbral o hacer *Early Stopping* sobre 16 placas tiene varianza altísima. Mantuvimos intacto el `test` oficial (624 placas) y dividimos `train+val` con `StratifiedGroupKFold` por paciente + auditoría SHA-256.
2. **¿Cómo garantizan en código que no hubo fuga de información?**  
   En la celda 6 de `pneumonia_xray_colab.ipynb` (y `src/data_utils.py`) hay 9 `assert` explícitos verificando intersección cero entre `train`, `val` y `test` a nivel de ruta de archivo, `patient_id` y hash `SHA-256`. Además, el `StandardScaler` y `pos_weight` se calculan únicamente con `train`.
3. **¿Por qué `pos_weight = 0.3478` es menor que 1?**  
   Porque en `BCEWithLogitsLoss`, `pos_weight = n_neg / n_pos = 1153 / 3315 = 0.3478`. Como la clase positiva (`PNEUMONIA`) es la mayoritaria (74.2 %), reducir su peso compensa el desbalance y penaliza proporcionalmente más los errores sobre la clase minoritaria (`NORMAL`).
4. **¿Por qué congelaron las capas BatchNorm en la Fase A de MobileNetV2?**  
   En `set_mobilenet_train_mode()` se dejan los bloques congelados en `.eval()` para que PyTorch no sobreescriba las medias/varianzas acumuladas de ImageNet mientras el clasificador inicial aún tiene gradientes ruidosos.
5. **¿Por qué la desviación estándar de AUC en Regresión Logística y MobileNetV2 congelada es `0.000`?**  
   Porque en ambos casos solo se optimiza un modelo lineal sobre entradas o características fijas (problema convexo / casi convexo), por lo que las 3 semillas convergen esencialmente al mismo óptimo.
6. **¿Por qué `Grad-CAM` usa `feats.retain_grad()` en lugar de un hook clásico sobre `features[-1]`?**  
   Porque los bloques de `MobileNetV2` usan `ReLU6(inplace=True)`, lo que en PyTorch puede provocar conflictos con `register_full_backward_hook`; llamar `feats.retain_grad()` sobre el tensor de salida de `model.features(x)` (`1280×7×7`) obtiene exactamente los gradientes $\partial y / \partial A^k$ sin efectos secundarios.
