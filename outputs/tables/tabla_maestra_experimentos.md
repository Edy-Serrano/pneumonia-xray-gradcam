# Tabla Maestra de Experimentos (3 Semillas: 42, 123, 999)

## Conjunto de Prueba Oficial (`test`)
| Etapa                           | Modelo                            |   Semillas | Sensibilidad    | Especificidad   | AUC-ROC         | F1-Score        | Exactitud (ref.)   |
|:--------------------------------|:----------------------------------|-----------:|:----------------|:----------------|:----------------|:----------------|:-------------------|
| Etapa 2A (Línea Base)           | Regresión Logística (64x64)       |          3 | 0.9821 ± 0.0000 | 0.3889 ± 0.0000 | 0.9031 ± 0.0000 | 0.8362 ± 0.0000 | 0.7596 ± 0.0000    |
| Etapa 2B (Red Densa)            | MLP (4096->256->64->1)            |          3 | 0.9846 ± 0.0068 | 0.4687 ± 0.0131 | 0.9082 ± 0.0180 | 0.8549 ± 0.0052 | 0.7911 ± 0.0076    |
| Etapa 3 (CNN Propia)            | CNN Propia desde cero (224x224)   |          3 | 0.9769 ± 0.0291 | 0.5684 ± 0.2015 | 0.9338 ± 0.0164 | 0.8754 ± 0.0337 | 0.8237 ± 0.0577    |
| Etapa 4A (CNN + Augmentation)   | CNN Propia + Augmentation         |          3 | 0.9590 ± 0.0622 | 0.6325 ± 0.2150 | 0.9436 ± 0.0034 | 0.8812 ± 0.0214 | 0.8365 ± 0.0419    |
| Etapa 4B (Transfer Congelado)   | MobileNetV2 Congelada + Aug       |          3 | 0.9427 ± 0.0155 | 0.8177 ± 0.0278 | 0.9617 ± 0.0000 | 0.9188 ± 0.0013 | 0.8958 ± 0.0016    |
| Etapa 4C (Transfer Fine-Tuning) | MobileNetV2 Fine-Tuning + Aug     |          3 | 0.9940 ± 0.0059 | 0.6453 ± 0.0925 | 0.9754 ± 0.0059 | 0.9012 ± 0.0201 | 0.8632 ± 0.0310    |
| Etapa 5 (Umbral Calibrado Val)  | MobileNetV2 + Umbral Youden (Val) |          3 | 0.9940 ± 0.0015 | 0.6652 ± 0.0428 | 0.9754 ± 0.0059 | 0.9058 ± 0.0100 | 0.8707 ± 0.0152    |

## Conjunto de Validación Sin Fuga (`val`)
| Etapa                           | Modelo                            |   Semillas | Sensibilidad    | Especificidad   | AUC-ROC         | F1-Score        | Exactitud (ref.)   |
|:--------------------------------|:----------------------------------|-----------:|:----------------|:----------------|:----------------|:----------------|:-------------------|
| Etapa 2A (Línea Base)           | Regresión Logística (64x64)       |          3 | 0.9779 ± 0.0000 | 0.9385 ± 0.0000 | 0.9912 ± 0.0000 | 0.9779 ± 0.0000 | 0.9675 ± 0.0000    |
| Etapa 2B (Red Densa)            | MLP (4096->256->64->1)            |          3 | 0.9797 ± 0.0018 | 0.9675 ± 0.0078 | 0.9970 ± 0.0001 | 0.9840 ± 0.0023 | 0.9765 ± 0.0034    |
| Etapa 3 (CNN Propia)            | CNN Propia desde cero (224x224)   |          3 | 0.9540 ± 0.0432 | 0.9658 ± 0.0392 | 0.9970 ± 0.0002 | 0.9700 ± 0.0179 | 0.9571 ± 0.0243    |
| Etapa 4A (CNN + Augmentation)   | CNN Propia + Augmentation         |          3 | 0.9288 ± 0.0755 | 0.9368 ± 0.0548 | 0.9942 ± 0.0004 | 0.9508 ± 0.0319 | 0.9309 ± 0.0411    |
| Etapa 4B (Transfer Congelado)   | MobileNetV2 Congelada + Aug       |          3 | 0.8981 ± 0.0179 | 0.9829 ± 0.0059 | 0.9858 ± 0.0002 | 0.9432 ± 0.0090 | 0.9205 ± 0.0117    |
| Etapa 4C (Transfer Fine-Tuning) | MobileNetV2 Fine-Tuning + Aug     |          3 | 0.9853 ± 0.0178 | 0.9795 ± 0.0154 | 0.9994 ± 0.0001 | 0.9889 ± 0.0066 | 0.9837 ± 0.0094    |
| Etapa 5 (Umbral Calibrado Val)  | MobileNetV2 + Umbral Youden (Val) |          3 | 0.9890 ± 0.0064 | 0.9880 ± 0.0059 | 0.9994 ± 0.0001 | 0.9923 ± 0.0022 | 0.9887 ± 0.0031    |
