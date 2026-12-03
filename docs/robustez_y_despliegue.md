# Robustez y despliegue

El entrenamiento conserva las pruebas de iluminación y desenfoque en `eval/resultados.json`. En 50 fotografías externas etiquetadas de RealWaste se observó 28 % de exactitud; no se afirma robustez ante cambios de dominio.

El video propio registró 1017 cuadros y 24.00 FPS efectivos en la ejecución de Colab; la inferencia aislada se mide por separado. Los pesos originales y TorchScript se incluyen en `models/`. TorchScript registró 4.78 ms por imagen frente a 6.63 ms para PyTorch en CPU.

La demostración clasifica el cuadro completo y no localiza residuos individuales. El uso industrial requeriría validación en nuevas cámaras, entornos y materiales.
