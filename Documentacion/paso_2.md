# Paso 2: Preparación del Entorno, Descarga de Datos y Partición sin Fuga

**Estado actual:** Terminado  
**Archivos implementados:** [`notebooks/pneumonia_xray_colab.ipynb`](../notebooks/pneumonia_xray_colab.ipynb) y [`src/data_utils.py`](../src/data_utils.py)

---

## 1. ¿Qué se debe hacer?
Preparar el proyecto y el cuaderno reproducible (`.ipynb`), automatizar la descarga del dataset de Kaggle, realizar el análisis exploratorio y construir particiones `train`, `val` y `test` verificando **cero fuga de información (*data leakage*)** entre pacientes (*Etapa 1 del método común*).

---

## 2. ¿Cómo se debe hacer?
1. **Fijar reproducibilidad global:** Crear una función `set_seed(seed)` que fije semillas en `random`, `numpy` y `torch` (usaremos las 3 semillas fijas: `42`, `123` y `999`).
2. **Descarga automática:** Usar `kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")` para que cualquier evaluador pueda correr el cuaderno de inicio a fin sin subir archivos manualmente.
3. **Corrección del conjunto de validación sin fuga por paciente:**
   * En la partición original de Kaggle, `test` tiene 624 imágenes bien separadas, pero `val` tiene **solo 16 imágenes** (insuficiente para seleccionar hiperparámetros y umbral con rigor).
   * Mantener **intacto el `test` original (624 imágenes)** para respetar la referencia de Kermany et al. (2018).
   * Extraer el **ID de paciente** de los nombres de archivo en `train` + `val` (ej. `person100_bacteria_475.jpeg` → paciente `person100`; los archivos `NORMAL2-IM-...` / `IM-...` se tratan por su identificador único) y usar `StratifiedGroupKFold` o partición agrupada estratificada (85 % `train`, 15 % `val`) para que **ninguna radiografía del mismo paciente aparezca simultáneamente en entrenamiento y validación**.
4. **Verificación por código (`assert`):** Imprimir una tabla con conteo de imágenes y pacientes por partición, ejecutando un `assert` explícito de que la intersección de pacientes/archivos entre `train`, `val` y `test` es `0`.
5. **Preprocesamiento base:** Unificar lectura en RGB/escala de grises, redimensionamiento estándar (ej. `224×224` para redes profundas y `64×64` aplanado solo para la línea base clásica si se requiere eficiencia en RAM) y cálculo de pesos de clase (`pos_weight` / `class_weight`) usando **únicamente** estadísticas de `train`.

---

## 3. ¿Para qué se debe hacer?
* Asegura el puntaje máximo en **"Planteamiento y datos (15 %)"** y **"Reproducibilidad (20 %)"**: la guía penaliza severamente las *"particiones discutibles"* o la *"fuga de información"*.
* Deja congeladas las particiones exactas sobre las que se compararán todos los modelos de los Pasos 3, 4 y 5 en igualdad de condiciones.
