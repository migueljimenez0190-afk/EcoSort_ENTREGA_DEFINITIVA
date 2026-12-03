# Datos utilizados

TrashNet: https://github.com/garythung/trashnet

Se descarga el archivo `dataset-resized.zip` de las fuentes públicas declaradas en `src/core.py`.
Se utilizan seis clases: cartón, vidrio, metal, papel, plástico y basura mixta.
Las imágenes no se incluyen en el repositorio.

La separación se realiza por digest SHA-256 de los archivos, evitando que imágenes idénticas aparezcan en más de una partición. El dataset no identifica sujetos, cámaras o sesiones: no se puede afirmar independencia de esas variables.

Los videos de demostración se aportan de manera independiente y nunca se emplean para entrenar.
