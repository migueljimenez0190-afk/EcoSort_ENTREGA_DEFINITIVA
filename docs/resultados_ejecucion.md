# Resultados experimentales — EcoSort Vision

Modelo seleccionado: **mobilenet_v3**. Evaluación de prueba: **76.83 % de exactitud**, **0.7467 de F1 macro**, sobre **505 fotografías**.

Validación: CNN 0.4599; MobileNetV3 0.7726 de F1 macro.

Prueba externa: **50 fotografías etiquetadas** de RealWaste, **28 % de exactitud** y **0.3431 F1 macro exploratorio**. Las clases externas no son completamente equivalentes a TrashNet; no se demuestra generalización satisfactoria.

Auditoría de 20 fotografías: **18 compatibles** visualmente, **2 ambiguas**. Se registran etiquetas, predicciones, SHA-256 y observaciones en `eval/auditoria20.csv`. No se cambiaron las etiquetas originales.

Demostración con video propio: **1,017 cuadros**, **17.39 segundos de contenido**, **24.00 FPS efectivos de procesamiento**, latencia media de inferencia **6.46 ms**. Los FPS describen el procesamiento en la ejecución de Colab, no una aplicación clínica o industrial.

Inferencia de CPU: PyTorch **6.63 ms**, TorchScript **4.78 ms** por imagen en la medición registrada; comparar siempre en el mismo hardware.

Limitaciones: clasificación de cuadro completo (no segmentación ni detección de múltiples objetos), caída de rendimiento fuera de dominio, dos etiquetas con ambigüedad visual y diferencias de iluminación/fondo.
