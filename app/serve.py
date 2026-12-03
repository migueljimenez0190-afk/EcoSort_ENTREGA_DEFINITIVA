"""Demostración de EcoSort mediante un único video externo."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from src.core import cargar_modelo, inferir_imagen, ETIQUETAS


def procesar_video(archivo, pesos='models/mobilenet_v3.pt', destino='results/demo_anotada.mp4'):
    modelo, _ = cargar_modelo(pesos, 'cpu')
    captura = cv2.VideoCapture(str(archivo))
    if not captura.isOpened():
        raise ValueError('Video no disponible')
    fps = captura.get(cv2.CAP_PROP_FPS) or 20
    ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
    Path(destino).parent.mkdir(parents=True, exist_ok=True)
    escritor = cv2.VideoWriter(str(destino), cv2.VideoWriter_fourcc(*'mp4v'), fps, (ancho, alto))
    total = 0
    try:
        while True:
            correcto, cuadro = captura.read()
            if not correcto:
                break
            probas, milisegundos = inferir_imagen(modelo, Image.fromarray(cv2.cvtColor(cuadro,cv2.COLOR_BGR2RGB)))
            clase = int(np.argmax(probas))
            cv2.putText(cuadro, f'{ETIQUETAS[clase]} {probas[clase]:.1%}', (15,35), cv2.FONT_HERSHEY_SIMPLEX, .7,(255,255,255),2)
            escritor.write(cuadro)
            total += 1
    finally:
        captura.release()
        escritor.release()
    return destino, total
