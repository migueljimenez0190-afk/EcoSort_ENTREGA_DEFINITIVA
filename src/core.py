"""Funciones de datos, modelos y evaluación de EcoSort Vision."""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torchvision import datasets, models, transforms

CLASES = ('cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash')
ETIQUETAS = ('Cartón', 'Vidrio', 'Metal', 'Papel', 'Plástico', 'Basura mixta')
URLS = (
    'https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip',
    'https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip',
)
MEDIA = (0.485, 0.456, 0.406)
DESV = (0.229, 0.224, 0.225)


def fijar_semilla(valor=42):
    random.seed(valor)
    np.random.seed(valor)
    torch.manual_seed(valor)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(valor)


def descargar_datos(carpeta='data', timeout=90):
    destino = Path(carpeta)
    raiz = destino / 'dataset-resized'
    if all((raiz / c).is_dir() for c in CLASES):
        return raiz
    destino.mkdir(parents=True, exist_ok=True)
    archivo = destino / 'dataset-resized.zip'
    errores = []
    if not archivo.exists() or archivo.stat().st_size < 1_000_000:
        for url in URLS:
            try:
                peticion = urllib.request.Request(url, headers={'User-Agent': 'EcoSortVision/1.0'})
                with urllib.request.urlopen(peticion, timeout=timeout) as origen, archivo.open('wb') as salida:
                    import shutil
                    shutil.copyfileobj(origen, salida)
                if not zipfile.is_zipfile(archivo):
                    raise ValueError('El contenido descargado no es ZIP')
                break
            except Exception as exc:
                errores.append(f'{url}: {exc}')
                archivo.unlink(missing_ok=True)
        else:
            raise RuntimeError('No se pudo descargar el dataset: ' + ' | '.join(errores))
    with zipfile.ZipFile(archivo) as z:
        for miembro in z.infolist():
            ruta = (destino / miembro.filename).resolve()
            if not ruta.is_relative_to(destino.resolve()):
                raise ValueError('Archivo ZIP con ruta no permitida')
        z.extractall(destino)
    if not all((raiz / c).is_dir() for c in CLASES):
        raise RuntimeError('El ZIP no contiene las seis carpetas esperadas')
    return raiz


def transformaciones(entrenamiento=False):
    pasos = [transforms.Resize((160, 160))]
    if entrenamiento:
        pasos += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(12),
                  transforms.ColorJitter(brightness=.18, contrast=.18)]
    pasos += [transforms.ToTensor(), transforms.Normalize(MEDIA, DESV)]
    return transforms.Compose(pasos)


def particiones(raiz, semilla=42):
    ds = datasets.ImageFolder(str(raiz))
    if tuple(ds.classes) != CLASES:
        raise ValueError(f'Clases imprevistas: {ds.classes}')
    muestras = [Path(x) for x, _ in ds.samples]
    etiquetas = np.array(ds.targets)
    digests = [hashlib.sha256(p.read_bytes()).hexdigest() for p in muestras]
    grupos = np.array(digests)
    indices = np.arange(len(etiquetas))
    primer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semilla)
    resto, prueba = next(primer.split(indices, etiquetas, grupos))
    segundo = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=semilla + 1)
    tr_local, va_local = next(segundo.split(resto, etiquetas[resto], grupos[resto]))
    train, val = resto[tr_local], resto[va_local]
    assert not (set(grupos[train]) & set(grupos[val]))
    assert not (set(grupos[train]) & set(grupos[prueba]))
    assert not (set(grupos[val]) & set(grupos[prueba]))
    return {'train': train.tolist(), 'val': val.tolist(), 'test': prueba.tolist()}, ds


def cargadores(raiz, particion, lote=32):
    de_train = datasets.ImageFolder(str(raiz), transform=transformaciones(True))
    de_eval = datasets.ImageFolder(str(raiz), transform=transformaciones(False))
    return {
        clave: torch.utils.data.DataLoader(
            torch.utils.data.Subset(de_train if clave == 'train' else de_eval, idx),
            batch_size=lote, shuffle=clave == 'train', num_workers=2,
            pin_memory=torch.cuda.is_available())
        for clave, idx in particion.items()
    }


class CNNBase(nn.Module):
    def __init__(self, clases=6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(96, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)))
        self.clasificador = nn.Sequential(nn.Flatten(), nn.Dropout(.25), nn.Linear(128, clases))

    def forward(self, x):
        return self.clasificador(self.features(x))


def crear_modelo(nombre, preentrenado=True):
    if nombre == 'cnn_base':
        return CNNBase()
    if nombre != 'mobilenet_v3':
        raise ValueError(f'Modelo no reconocido: {nombre}')
    pesos = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if preentrenado else None
    modelo = models.mobilenet_v3_small(weights=pesos)
    entrada = modelo.classifier[-1].in_features
    modelo.classifier[-1] = nn.Linear(entrada, len(CLASES))
    if preentrenado:
        for p in modelo.features.parameters():
            p.requires_grad = False
        for p in modelo.features[-1].parameters():
            p.requires_grad = True
    return modelo


def evaluar(modelo, cargador, dispositivo):
    modelo.eval()
    reales, predichos, probabilidades = [], [], []
    with torch.inference_mode():
        for x, y in cargador:
            logits = modelo(x.to(dispositivo))
            proba = torch.softmax(logits, dim=1).cpu().numpy()
            predichos.extend(proba.argmax(1).tolist())
            reales.extend(y.numpy().tolist())
            probabilidades.extend(proba.tolist())
    return {
        'accuracy': float(accuracy_score(reales, predichos)),
        'f1_macro': float(f1_score(reales, predichos, average='macro', zero_division=0)),
        'confusion': confusion_matrix(reales, predichos, labels=list(range(6))).tolist(),
        'report': classification_report(reales, predichos, labels=list(range(6)),
                                        target_names=ETIQUETAS, zero_division=0, output_dict=True),
        'real': reales, 'pred': predichos, 'proba': probabilidades,
    }


def entrenar_modelo(nombre, cargadores_datos, dispositivo, carpeta='models', epocas=6):
    fijar_semilla()
    modelo = crear_modelo(nombre).to(dispositivo)
    etiquetas = np.array(cargadores_datos['train'].dataset.dataset.targets)
    indices = cargadores_datos['train'].dataset.indices
    conteos = np.bincount(etiquetas[indices], minlength=6)
    pesos = len(indices) / np.maximum(conteos * 6, 1)
    criterio = nn.CrossEntropyLoss(weight=torch.tensor(pesos, dtype=torch.float32, device=dispositivo))
    optimizador = torch.optim.AdamW(filter(lambda p: p.requires_grad, modelo.parameters()), lr=5e-4)
    salida = Path(carpeta)
    salida.mkdir(parents=True, exist_ok=True)
    historia, mejor, sin_mejora = [], -1, 0
    archivo = salida / f'{nombre}.pt'
    for epoca in range(1, epocas + 1):
        modelo.train()
        perdida, total = 0., 0
        for imagenes, etiquetas_lote in cargadores_datos['train']:
            imagenes, etiquetas_lote = imagenes.to(dispositivo), etiquetas_lote.to(dispositivo)
            optimizador.zero_grad(set_to_none=True)
            pred = modelo(imagenes)
            loss = criterio(pred, etiquetas_lote)
            loss.backward()
            optimizador.step()
            perdida += float(loss.item()) * len(etiquetas_lote)
            total += len(etiquetas_lote)
        val = evaluar(modelo, cargadores_datos['val'], dispositivo)
        fila = {'modelo': nombre, 'epoca': epoca, 'loss_train': perdida / total,
                'f1_val': val['f1_macro'], 'accuracy_val': val['accuracy']}
        historia.append(fila)
        print(f'{nombre}: época {epoca}/{epocas} | pérdida {fila["loss_train"]:.4f} | F1 val {fila["f1_val"]:.4f}', flush=True)
        if val['f1_macro'] > mejor + 1e-4:
            mejor, sin_mejora = val['f1_macro'], 0
            torch.save({'modelo': nombre, 'state_dict': modelo.state_dict(), 'clases': list(CLASES),
                        'etiquetas': list(ETIQUETAS), 'imagen': 160}, archivo)
        else:
            sin_mejora += 1
            if sin_mejora >= 3:
                break
    return historia, mejor, archivo


def cargar_modelo(ruta, dispositivo='cpu'):
    estado = torch.load(ruta, map_location='cpu', weights_only=True)
    modelo = crear_modelo(estado['modelo'], preentrenado=False)
    modelo.load_state_dict(estado['state_dict'])
    modelo.to(dispositivo).eval()
    return modelo, estado


def inferir_imagen(modelo, imagen, dispositivo='cpu'):
    if not isinstance(imagen, Image.Image):
        imagen = Image.fromarray(np.asarray(imagen).astype('uint8')).convert('RGB')
    tensor = transformaciones(False)(imagen.convert('RGB')).unsqueeze(0).to(dispositivo)
    t0 = time.perf_counter()
    with torch.inference_mode():
        probas = torch.softmax(modelo(tensor), 1)[0].cpu().numpy()
    return probas, (time.perf_counter() - t0) * 1000


def medir_latencia(modelo, dispositivo='cpu', repeticiones=35):
    tensor = torch.rand(1, 3, 160, 160, device=dispositivo)
    muestra = []
    for i in range(repeticiones + 5):
        t0 = time.perf_counter()
        with torch.inference_mode():
            modelo(tensor)
        if dispositivo.startswith('cuda'):
            torch.cuda.synchronize()
        if i >= 5:
            muestra.append((time.perf_counter()-t0)*1000)
    return {'media_ms': float(np.mean(muestra)), 'p95_ms': float(np.percentile(muestra, 95)),
            'fps_inferencia': float(1000 / np.mean(muestra))}


def robustez(modelo, cargador, dispositivo, limite=250):
    dataset = cargador.dataset
    nombres = ('original', 'oscurecimiento', 'desenfoque')
    resultados = {}
    for tipo in nombres:
        reales, pred = [], []
        for i in range(min(len(dataset), limite)):
            imagen, y = dataset[i]
            if tipo != 'original':
                tensor = imagen * torch.tensor(DESV)[:, None, None] + torch.tensor(MEDIA)[:, None, None]
                foto = transforms.ToPILImage()(tensor.clamp(0,1))
                foto = ImageEnhance.Brightness(foto).enhance(.5) if tipo == 'oscurecimiento' else foto.filter(ImageFilter.GaussianBlur(2))
                imagen = transformaciones(False)(foto)
            with torch.inference_mode():
                res = modelo(imagen.unsqueeze(0).to(dispositivo)).argmax(1).item()
            reales.append(int(y)); pred.append(res)
        resultados[tipo] = float(f1_score(reales, pred, average='macro', zero_division=0))
    return resultados
