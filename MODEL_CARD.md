# Ficha del modelo — EcoSort Vision

**Versión:** 1.0 (entrenamiento y evaluación ejecutados).

**Tipo:** clasificador supervisado de imagen RGB; seis clases de materiales.

**Arquitecturas:** CNN ligera desde cero y MobileNetV3-Small con fine-tuning parcial. La selección depende de F1 macro de validación, no del conjunto de prueba.

**Datos:** TrashNet de Gary Thung y Mindy Yang, 2,527 imágenes. División estratificada por grupos de SHA-256, con semilla 42. El dataset no proporciona identidades ni sesiones suficientes para asegurar separación por persona o escena.

**Uso previsto:** actividades educativas, demostraciones y prototipos de clasificación de materiales presentes de forma dominante en la imagen.

**No previsto:** clasificación industrial automatizada sin supervisión, detección/localización de objetos múltiples, decisiones médicas o sancionatorias, asesoría normativa de reciclaje.

**Evaluación:** F1 macro, exactitud, matriz de confusión, cinco errores, degradación con oscuridad/desenfoque y latencia. Resultados observados: F1 macro prueba 0.7467; exactitud prueba 0.7683. Detalles en `eval/resultados.json`. Prueba externa: exactitud 0.28 sobre 50 imágenes; el cambio de dominio reduce el desempeño.

**Sesgos:** iluminación, fondos, categorías visuales similares, distribución de residuos y recolección sesgada. Mitigaciones: aumento de datos, balance de la pérdida, prueba externa y umbral de confianza.

**Privacidad:** la cámara en vivo se procesa en memoria. El vídeo subido al módulo de procesamiento se utiliza para crear el video anotado localmente en el entorno de ejecución; no se publica automáticamente.

**Interpretabilidad:** probabilidades de seis clases y análisis visual de errores; una probabilidad de clase no representa una certeza calibrada.

**Optimización:** se exporta una variante TorchScript. Su rendimiento debe compararse con el modelo sin exportar antes de declarar una mejora.
