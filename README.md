# EcoSort Vision — Clasificación de residuos

**Autor:** Miguel Ángel Jiménez Jiménez. Proyecto académico individual de visión por computadora, Universidad de Guadalajara.

**Propósito:** clasificar el material predominante de imágenes y video en seis categorías: cartón, vidrio, metal, papel, plástico y basura mixta. No detecta cada objeto de una escena ni determina su disposición municipal.

## Evidencia experimental

- TrashNet: 2,527 imágenes, separadas para entrenamiento, validación y prueba (semilla 42).
- Comparación propia: CNN básica frente a MobileNetV3-Small. Selección por F1 de validación.
- Prueba final: **76.83 %** de exactitud, **0.7467** de F1 macro (505 imágenes).
- Prueba externa: **50 imágenes**, exactitud **28 %**; caída de generalización documentada.
- Auditoría: 20 fotografías revisadas visualmente; 18 compatibles, 2 ambiguas. Sin reetiquetado arbitrario.
- Video propio: 1017 cuadros, 24.00 FPS efectivos registrados.
- TorchScript: 4.78 ms frente a 6.63 ms en PyTorch para la prueba de CPU.

## Entregables

- `notebooks/EcoSort_Colab.ipynb`: notebook **original ejecutado**, conservado íntegro y con sus salidas de Colab. Incluye videos incrustados; los MP4 también están disponibles por separado.
- `src/`, `app/`, `models/`: código, demo, pesos y exportación.
- `eval/`: particiones, resultados, auditoría de etiquetas, predicciones, latencias y prueba externa.
- `docs/figuras/`: matriz de confusión, curvas, Grad-CAM, errores y auditoría visual.
- `docs/videos/`: video original, procesado y video narrado de defensa.
- `docs/defensa.pdf`: presentación; también se incluyen fichas técnica, ética y del dataset.

## Ejecución

El flujo de entrenamiento y evaluación usa imágenes de los datasets; el video propio corresponde a la demostración final. Descarga automáticamente TrashNet y RealWaste para entrenamiento, evaluación y prueba externa. Si se encuentran pesos de modelos anteriores en `models/`, se reutilizan; no se necesita repetir el entrenamiento para inspeccionar la evidencia ya incluida.

Para reproducir desde cero con los comandos de la carpeta del proyecto:

```bash
python -m pip install -r requirements.txt
python -m src.pipeline --epocas 6
```

La demostración del notebook procesa el video personal una sola vez. Los archivos del ZIP ya incluyen la evidencia real de la ejecución.

## Limitaciones y ética

Las 50 fotografías externas registraron un rendimiento bajo (28 %). Los resultados no demuestran que el sistema sirva para clasificación industrial. Los ejemplos 3 y 7 de la auditoría visual permanecen ambiguos; no se cambiaron etiquetas sin evidencia. No se identifican personas ni se almacena información personal necesaria para la clasificación.

## Créditos y uso de IA

Dataset TrashNet: Gary Thung y Mindy Yang (`https://github.com/garythung/trashnet`). Pesos preentrenados MobileNetV3: TorchVision. Se empleó ChatGPT para apoyo en código y redacción; entrenamiento, mediciones y demostración proceden de la ejecución en Colab. Licencia MIT para el código propio; las licencias de terceros se respetan por separado.
