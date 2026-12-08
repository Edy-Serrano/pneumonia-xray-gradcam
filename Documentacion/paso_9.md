# Paso 9: Auditoría Final contra la Rúbrica y Verificación de Entregables

**Estado actual:** Aún falta

---

## 1. ¿Qué se debe hacer?
Ejecutar una revisión integral de calidad antes de enviar el proyecto para comprobar que el cuaderno, la aplicación desplegada y el reporte cumplan sin omisiones todos los criterios del nivel **"Logrado" (100 %)** de la rúbrica oficial y los requisitos de [entregables.md](./entregables.md).

---

## 2. ¿Cómo se debe hacer?
Revisar y marcar punto por punto la siguiente lista de control sobre los artefactos terminados:

### A. Auditoría por Criterio de la Rúbrica (Sustentación)
- [ ] **1. Planteamiento y datos (15 %):**
  - ¿Están declarados explícitamente $T$, $E$ y $P$ en el sentido de Mitchell (1997)?
  - ¿Existe verificación por código (`assert`) de que ningún paciente se repite entre `train`, `val` y `test`?
  - ¿Están citados en APA 7 el dataset, los artículos base y los modelos preentrenados?
- [ ] **2. Método (25 %):**
  - ¿Se recorrieron en orden **todas** las etapas (1. Datos → 2. Regresión Logística y MLP → 3. CNN propia desde cero → 4. Augmentation y `MobileNetV2` → 5. Evaluación/Grad-CAM) sin saltarse ninguna?
  - ¿Cada salto entre etapas tiene una justificación técnica escrita basada en lo observado en la etapa anterior?
- [ ] **3. Evaluación (25 %):**
  - ¿Todos los modelos aparecen comparados en **una misma Tabla Maestra** con las mismas particiones?
  - ¿Se reportan **Sensibilidad, Especificidad y AUC** (no solo exactitud) con **3 semillas distintas** (`media ± desviación estándar`)?
  - ¿Se discute y justifica el **umbral de decisión** elegido en validación y existe una sección de **análisis de errores** (FP y FN)?
- [ ] **4. Interpretación (15 %):**
  - ¿Se incluyen mapas `Grad-CAM` tanto para **aciertos** como para **errores**?
  - ¿Hay interpretación escrita sobre *qué mira el modelo*, posibles atajos espurios (*shortcut learning*) y límites/sesgos del dataset pediátrico?
- [ ] **5. Reproducibilidad y comunicación (20 %):**
  - ¿El cuaderno `.ipynb` corre limpio de principio a fin (*Restart & Run All*) sin rutas locales rotas ni errores?
  - ¿El informe tiene **máximo 10 páginas**, redacción clara e incluye al final la **Declaración de uso de IA**?
  - ¿Los 3 integrantes dominan cada celda del cuaderno y la exposición entra en **12 minutos**?

### B. Verificación de [entregables.md](./entregables.md) (Prueba en ventana de incógnito)
- [ ] **Reporte PDF** generado, revisado (≤ 10 páginas) y listo para enviar.
- [ ] **Link del dataset** abre correctamente sin permisos privados bloqueados.
- [ ] **Link de despliegue en línea** carga la app web activa, procesa imágenes de prueba sin caerse, muestra el aviso de uso académico y renderiza el `Grad-CAM`.

---

## 3. ¿Para qué se debe hacer?
* Evita perder puntos por descuidos formales de última hora (rutas locales que fallan al reejecutar el cuaderno, enlaces caídos, exceso de páginas o falta de la declaración de IA) y asegura alcanzar el nivel **"Logrado"** en el 100 % de la rúbrica.
