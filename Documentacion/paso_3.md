# Paso 3: Implementación de Línea Base Clásica y MLP

**Estado actual:** Terminado  
**Archivos implementados:** [`notebooks/pneumonia_xray_colab.ipynb`](../notebooks/pneumonia_xray_colab.ipynb), [`src/evaluation.py`](../src/evaluation.py) y [`src/baseline_mlp.py`](../src/baseline_mlp.py)

---

## 1. ¿Qué se debe hacer?
Implementar y evaluar los dos primeros modelos exigidos en la ruta del dominio (*Etapa 2 del método común / Avance 1*):
1. **Línea base clásica:** Regresión Logística sobre píxeles aplanados.
2. **Red neuronal densa:** Perceptrón Multicapa (**MLP**) sin capas convolucionales.

Además, crear la **Tabla Maestra de Experimentos** donde se irán registrando todas las etapas con las mismas particiones y las 3 semillas (`42`, `123`, `999`).

---

## 2. ¿Cómo se debe hacer?
1. **Función única de evaluación:** Programar una función `evaluate_model()` que calcule siempre sobre `val` y `test`:
   * **Sensibilidad** (*Recall* clase `PNEUMONIA`)
   * **Especificidad** (*Recall* clase `NORMAL` = $TN / (TN + FP)$)
   * **AUC-ROC**
   * **F1-Score** y **Exactitud** (*Accuracy*, solo como referencia secundaria)
2. **Modelo 1 — Regresión Logística (`scikit-learn`):**
   * Redimensionar las imágenes en escala de grises a `64×64` (4,096 características por imagen) y estandarizar píxeles (`StandardScaler` ajustado **solo en `train`**).
   * Entrenar `LogisticRegression(class_weight='balanced', max_iter=1000, random_state=seed)` para las 3 semillas (`42, 123, 999`).
3. **Modelo 2 — MLP (`PyTorch`):**
   * Entrada aplanada (`64×64 = 4096`) → `Linear(4096, 256)` + `BatchNorm1d` + `ReLU` + `Dropout(0.3)` → `Linear(256, 64)` + `ReLU` → `Linear(64, 1)`.
   * Función de pérdida ponderada `BCEWithLogitsLoss(pos_weight=...)` para compensar el desbalance, optimizador `Adam` y *Early Stopping* monitoreando `AUC` en `val`.
   * Ejecutar el entrenamiento completo con las **3 semillas** y guardar `media ± desviación estándar`.
4. **Registrar en la Tabla Maestra:** Guardar los resultados en un archivo CSV/JSON (`resultados_experimentos.csv`) y mostrar la primera tabla comparativa y justificación de por qué aplanar píxeles pierde la estructura espacial 2D del tórax.

---

## 3. ¿Para qué se debe hacer?
* En las diapositivas de la Sesión 14 el profesor define la línea base como *"el grupo de control de un ensayo clínico: sin él no se sabe si el tratamiento sirvió"*.
* Cubre directamente los criterios de **"Método (25 %)"** y **"Evaluación (25 %)"**, demostrando cuánto mejora (o no) una red profunda frente a métodos simples.
