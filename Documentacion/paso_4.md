# Paso 4: Diseño y Entrenamiento de una CNN Propia desde Cero

**Estado actual:** Terminado  
**Archivos implementados:** [`notebooks/pneumonia_xray_colab.ipynb`](../notebooks/pneumonia_xray_colab.ipynb) y [`src/custom_cnn.py`](../src/custom_cnn.py)

---

## 1. ¿Qué se debe hacer?
Diseñar una Red Neuronal Convolucional (**CNN**) propia y entrenarla **desde cero** (*from scratch*, sin pesos preentrenados y aún sin *transfer learning*), evaluándola con las 3 semillas y agregándola a la Tabla Maestra (*Etapa 3 del método común*).

---

## 2. ¿Cómo se debe hacer?
1. **Justificar el cambio respecto al Paso 3:** Explicar que, a diferencia del MLP (que destruye la vecindad espacial al aplanar la imagen), las convoluciones 2D explotan la localidad espacial y reducen drásticamente el número de parámetros.
2. **Arquitectura propuesta (clara, ligera y explicable línea por línea):**
   * Entrada: imágenes de `224×224` (1 o 3 canales normalizados).
   * **3 o 4 Bloques Convolucionales:** `Conv2d(kernel=3×3, padding=1)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2×2)` (escalando canales: `16 → 32 → 64 → 128`).
   * **Cabeza clasificadora:** `AdaptiveAvgPool2d((1, 1))` (*Global Average Pooling*, que además facilita `Grad-CAM` y evita sobreajuste) → `Dropout(0.4)` → `Linear(128, 1)`.
3. **Entrenamiento riguroso (sin *augmentation* todavía para aislar el efecto en la tabla):**
   * Nota metodológica importante: entrenar esta Etapa 3 **sin** *Data Augmentation* (o evaluar el efecto del *augmentation* recién en el Paso 5) permite aislar exactamente cuánto aporta pasar de `MLP` a `CNN propia` en la Tabla Maestra.
   * Usar `BCEWithLogitsLoss(pos_weight=...)`, `Adam(lr=1e-3)`, *ReduceLROnPlateau* / *Early Stopping* sobre `val` AUC.
4. **Corrida con 3 semillas (`42, 123, 999`):**
   * Graficar curvas de pérdida y AUC (`train` vs. `val`) para diagnosticar sobreajuste (*overfitting*) y usar ese diagnóstico como **justificación explícita** para introducir *Data Augmentation* y *Transfer Learning* en el Paso 5.
   * Añadir la fila `Etapa 3: CNN Propia` (`media ± std`) a la Tabla Maestra.

---

## 3. ¿Para qué se debe hacer?
* Es requisito obligatorio del criterio **"Método (25 %)"**: omitir la CNN desde cero o no justificar la transición hacia *transfer learning* baja automáticamente la calificación al nivel *"En proceso"*.
* Al ser una arquitectura compacta diseñada por el equipo, garantiza que **cualquier integrante pueda explicar cada capa y dimensión de tensores** durante la sustentación oral.
