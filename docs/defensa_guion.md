# Defensa técnica — 12 minutos

1. Problema y usuario: clasificación preliminar de residuos.
2. Origen, seis clases, revisión y particiones de TrashNet.
3. Arquitectura CNN pequeña frente a MobileNetV3-Small; transferencia de aprendizaje.
4. Entrenamiento propio, curvas y selección por F1 de validación.
5. Evaluación sobre prueba reservada, matriz de confusión y cinco errores.
6. Robustez ante desenfoque y oscuridad.
7. Demostración continua con video propio: etiquetas, confianza y FPS.
8. Limitaciones, ética, licencias y reproducibilidad.

**Preguntas probables:** por qué se eligió F1 macro, por qué no se usan imágenes de prueba para seleccionar modelo, cómo se manejan imágenes duplicadas y qué ocurre si cambia el umbral de confianza.

La versión de `docs/defensa.pdf` proviene de la ejecución del notebook; cifras auditables en `eval/resultados.json` y `eval/demo_metricas.json`.
