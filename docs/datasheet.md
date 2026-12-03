# Datasheet — TrashNet

## Origen y propósito

Fuente primaria: https://github.com/garythung/trashnet

Autores originales: Gary Thung y Mindy Yang. Dataset para clasificación visual de residuos por material, con 2,527 imágenes.

## Clases

`cardboard`, `glass`, `metal`, `paper`, `plastic` y `trash`. Sus frecuencias reales se calculan y registran en `eval/particiones.json` durante la ejecución, evitando copiar cifras no verificadas.

## Etiquetado

La estructura de carpetas distribuye las imágenes por clase. No se dispone de una auditoría completa de todas las etiquetas ni de metadatos sistemáticos sobre cámara, sujeto y lugar.

## Particiones

Estrategia con semilla 42 y `StratifiedGroupKFold` sobre SHA-256 del contenido, para evitar imágenes idénticas entre entrenamiento, validación y prueba. No garantiza independencia de imágenes distintas de un mismo objeto.

## Auditoría manual

Requisito de la rúbrica: revisar al menos 20 imágenes y documentar correcciones. Se incluye una cuadrícula de 20 muestras en el notebook; **no se presume realizada la revisión humana**. El documento se actualizará con el número de errores reales tras esa auditoría.

## Licencia y condiciones

El dataset está disponible en el repositorio de sus autores. Se conserva la atribución y se evita subir una copia del dataset a GitHub. Revisar los términos del repositorio fuente antes de redistribuir las imágenes.

## Representación y limitaciones

La base no garantiza cubrir variedad de hogares, comercios y mercados de Guadalajara, objetos compuestos ni ambientes con residuos superpuestos. Las pruebas locales independientes ayudan a conocer ese cambio de dominio.
