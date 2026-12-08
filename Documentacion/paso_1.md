# Paso 1: Elección del Tema, Dataset y Planteamiento Formal (T, E, P)

**Estado actual:** Terminado

---

## 1. ¿Qué se debe hacer?
Seleccionar el dominio más viable del curso, fijar un único dataset público con licencia académica y declarar formalmente el problema de aprendizaje automático mediante **Tarea ($T$)**, **Experiencia ($E$)** y **Medida de Desempeño ($P$)** siguiendo a Mitchell (1997, cap. 1).

### Decisiones fijadas para el proyecto:
* **Dominio elegido:** Imágenes médicas (Clasificación de radiografías pediátricas de tórax).
* **Dataset elegido:** *Chest X-Ray Images (Pneumonia)* de **Kermany et al. (2018)** alojado en Kaggle:  
  `https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia` (Fuente primaria DOI: `10.17632/rscbjbr9sj.3`).
* **Formalización de Mitchell (1997):**
  * **Tarea ($T$):** Clasificación binaria de radiografías de tórax anteroposteriores en dos categorías: `NORMAL` (0) o `PNEUMONIA` (1).
  * **Experiencia ($E$):** Conjunto de 5,856 radiografías de tórax pediátricas etiquetadas por médicos especialistas a partir del estudio de Kermany et al. (2018).
  * **Desempeño ($P$):** **Sensibilidad** (*Recall* de neumonía), **Especificidad** (*Recall* de clase normal) y **AUC-ROC** (complementadas con F1-Score; se descarta usar la exactitud sola debido al fuerte desbalance de clases).

---

## 2. ¿Cómo se debe hacer?
1. Documentar esta definición ($T, E, P$) en la sección introductoria del cuaderno reproducible y en la Sección 1 del reporte final (y en la Propuesta de 2 páginas si aplica entrega previa).
2. Registrar desde el inicio las dos citas obligatorias en formato **APA 7.ª edición**:
   * El artículo original: *Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. Cell, 172(5), 1122–1131.*
   * El repositorio de datos (Mendeley Data / Kaggle) como enlace oficial del dataset para `entregables.md`.
3. Declarar los riesgos principales del dominio: desbalance de clases (~74 % neumonía vs. ~26 % normal), carpeta `val` original muy pequeña (16 imágenes) y posibles artefactos radiológicos (marcas de texto como "R"/"L", cables o bordes).

---

## 3. ¿Para qué se debe hacer?
* Cumple directamente con el criterio **"Planteamiento y datos (15 %)"** de la rúbrica, que exige declarar $T, E, P$ con claridad y citar las fuentes.
* Evita perder tiempo recolectando o etiquetando imágenes manualmente, permitiendo concentrar el esfuerzo en el rigor experimental y en el despliegue web.
