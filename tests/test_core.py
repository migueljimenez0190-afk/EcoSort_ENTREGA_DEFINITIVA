from pathlib import Path
import numpy as np
import torch
from PIL import Image

from src.core import CNNBase, CLASES, crear_modelo, inferir_imagen, transformaciones


def test_clases():
    assert len(CLASES)==6
    assert len(set(CLASES))==6


def test_cnn_forward():
    modelo=CNNBase().eval()
    with torch.no_grad():
        out=modelo(torch.randn(2,3,160,160))
    assert out.shape==(2,6)
    assert torch.isfinite(out).all()


def test_preprocesamiento():
    imagen=Image.new('RGB',(100,100),'white')
    tensor=transformaciones(False)(imagen)
    assert tensor.shape==(3,160,160)


def test_inferencia():
    modelo=CNNBase().eval()
    p, ms=inferir_imagen(modelo,Image.new('RGB',(64,64),'blue'))
    assert abs(sum(p)-1)<1e-5
    assert ms>=0
