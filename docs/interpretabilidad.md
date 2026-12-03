# Interpretabilidad

Se generaron mapas Grad-CAM con el bloque convolucional final de MobileNetV3-Small, disponibles en `docs/figuras/gradcam.png`. Las regiones resaltadas identifican activaciones influyentes, no prueban que el modelo reconozca propiedades físicas del material. Se presentan imágenes originales y mapas superpuestos para su inspección.

Se documentaron cinco errores representativos en `docs/analisis_cinco_errores.md`. La probabilidad más alta no constituye certeza y debe interpretarse con las métricas y errores observados.
