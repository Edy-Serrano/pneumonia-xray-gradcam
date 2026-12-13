# Paso 8: Redacción del Reporte Científico y Material de Exposición

**Estado actual:** Terminado — Informe final compilado en [`informe/informe.pdf`](../informe/informe.pdf) (8 páginas, APA 7 y Declaración de IA), presentación de 12 min en [`presentacion/presentacion.pdf`](../presentacion/presentacion.pdf) y guion en [`presentacion/guion_exposicion_12min.md`](../presentacion/guion_exposicion_12min.md)

---

## 1. ¿Qué se debe hacer?
Redactar el **reporte final** (máximo **10 páginas**, estructurado como un artículo científico corto) integrando tablas, gráficas, enlaces requeridos, referencias en **APA 7.ª edición** y la **Declaración de uso de IA**; además, estructurar la presentación de **12 minutos** para la sustentación.

---

## 2. ¿Cómo se debe hacer?
1. **Estructura del Reporte (máximo 10 páginas estrictas):**
   * **Título, Autores y Resumen (*Abstract*):** Síntesis de 150–200 palabras con problema, método de 5 etapas y resultados clave.
   * **1. Introducción y Planteamiento Formal:** Contexto clínico y definición explícita de **$T$, $E$ y $P$** (Mitchell, 1997).
   * **2. Conjunto de Datos y Partición sin Fuga:** Descripción de Kermany et al. (2018), **enlace público al dataset**, desbalance de clases y protocolo de separación por paciente (`train / val / test`).
   * **3. Metodología Progresiva:** Explicación concisa y **justificación de cada transición**:
     1. Regresión Logística y MLP (Paso 3).
     2. CNN propia entrenada desde cero (Paso 4).
     3. *Image Augmentation* anatómico y *Transfer Learning* con `MobileNetV2` (Paso 5).
   * **4. Evaluación Experimental:** La **Tabla Maestra única** (todas las etapas con las mismas particiones, `media ± std` de las **3 semillas** en Sensibilidad, Especificidad, AUC y F1), curvas de aprendizaje y análisis del **umbral de decisión**.
   * **5. Análisis de Errores e Interpretabilidad (`Grad-CAM`):** Matriz de confusión, figura de `Grad-CAM` en aciertos (TP, TN) y fallos (FP, FN), discusión de *shortcut learning*, sesgos pediátricos y límites clínicos.
   * **6. Reproducibilidad y Despliegue en Línea:** Captura de la aplicación web, **link del despliegue en línea** y **link al repositorio / cuaderno reproducible**.
   * **7. Conclusiones.**
   * **Referencias (APA 7.ª edición):** Citar obligatoriamente a *Mitchell (1997)*, *Kermany et al. (2018)*, *Howard et al. (2017)*, *Selvaraju et al. (2017)*, *Shorten & Khoshgoftaar (2019)*, *Goodfellow et al. (2016)*, además del dataset y librerías usadas.
   * **Declaración de uso de Inteligencia Artificial (obligatoria al final):** Indicar qué herramientas de IA se usaron, para qué tareas (apoyo en código/redacción) y cómo el equipo verificó cada cálculo y resultado (siguiendo el modelo del docente en la guía).
2. **Guion de Exposición y Demo (12 minutos exactos, 3 integrantes):**
   * **Min 0–3 (Integrante 1):** Problema, $T, E, P$, dataset y prueba de partición sin fuga por paciente.
   * **Min 3–7 (Integrante 2):** Evolución metodológica (Línea base → MLP → CNN propia → MobileNetV2) y Tabla Maestra con 3 semillas.
   * **Min 7–10 (Integrante 3):** Umbral clínico, análisis de errores y hallazgos de `Grad-CAM` + sesgos.
   * **Min 10–12 (Demo en vivo):** Abrir el **link de despliegue en línea**, probar una radiografía normal y una con neumonía, mover el umbral y mostrar `Grad-CAM`.
   * *Preparación individual:* Repasar el cuaderno línea por línea para que **cualquier integrante pueda explicar cualquier bloque de código** ante preguntas del jurado.

---

## 3. ¿Para qué se debe hacer?
* Satisface el primer entregable de [entregables.md](./entregables.md) (*"Enviar reporte"*) y el criterio **"Reproducibilidad y comunicación (20 %)"** de la rúbrica, además de blindar las reglas de **Integridad académica (Sección 7)**.
