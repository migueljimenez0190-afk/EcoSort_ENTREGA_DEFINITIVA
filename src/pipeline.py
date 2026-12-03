"""Entrenamiento y evaluación reproducibles."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay
from torchvision import datasets
from PIL import Image

from src.core import (CLASES, ETIQUETAS, cargar_modelo, cargadores,
                      descargar_datos, entrenar_modelo, evaluar, fijar_semilla,
                      medir_latencia, particiones, robustez)


def ejecutar(destino='.', epocas=6, lote=32, ruta_datos=None):
    base = Path(destino)
    for carpeta in ('models', 'eval', 'docs/figuras'):
        (base / carpeta).mkdir(parents=True, exist_ok=True)
    fijar_semilla(42)
    raiz = Path(ruta_datos) if ruta_datos else descargar_datos(base / 'data')
    grupos, ds = particiones(raiz)
    (base / 'eval/particiones.json').write_text(json.dumps({
        'semilla': 42, 'datos': str(raiz), 'conteos': {k: Counter(ds.targets[i] for i in v) for k, v in grupos.items()},
        'indices': grupos}, indent=2, ensure_ascii=False, default=dict), encoding='utf8')
    print('Particiones:', {x: len(y) for x,y in grupos.items()}, flush=True)
    loaders = cargadores(raiz, grupos, lote=lote)
    dispositivo = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Dispositivo:', dispositivo, flush=True)
    historial, validacion = [], {}
    for nombre in ('cnn_base', 'mobilenet_v3'):
        h, f1, ruta = entrenar_modelo(nombre, loaders, dispositivo, base/'models', epocas)
        historial.extend(h)
        validacion[nombre] = f1
    with (base / 'eval/historial.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=['modelo','epoca','loss_train','f1_val','accuracy_val'])
        w.writeheader(); w.writerows(historial)
    elegido = max(validacion, key=validacion.get)
    modelo, _ = cargar_modelo(base / 'models' / f'{elegido}.pt', dispositivo)
    test = evaluar(modelo, loaders['test'], dispositivo)
    latencia = medir_latencia(modelo, dispositivo)
    robusto = robustez(modelo, loaders['test'], dispositivo)
    resumen = {'mejor_modelo': elegido, 'f1_validacion': validacion,
               'test': {k:v for k,v in test.items() if k not in ('real','pred','proba')},
               'latencia':latencia,'robustez':robusto,
               'tamano_particiones':{k:len(v) for k,v in grupos.items()},
               'hardware':{'dispositivo':dispositivo,'gpu':torch.cuda.get_device_name(0) if dispositivo=='cuda' else None}}
    (base/'eval/resultados.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding='utf8')
    plt.figure(figsize=(8,4))
    for n in validacion:
        puntos=[r for r in historial if r['modelo']==n]
        plt.plot([r['epoca'] for r in puntos], [r['f1_val'] for r in puntos], marker='o', label=n)
    plt.title('F1 macro en validación');plt.xlabel('Época');plt.ylabel('F1 macro');plt.legend();plt.tight_layout()
    plt.savefig(base/'docs/figuras/curvas_validacion.png',dpi=150);plt.close()
    disp=ConfusionMatrixDisplay(np.asarray(test['confusion']),display_labels=ETIQUETAS)
    disp.plot(cmap='Blues',xticks_rotation=35,values_format='d')
    plt.tight_layout();plt.savefig(base/'docs/figuras/matriz_confusion.png',dpi=150);plt.close()
    errores=[(i, a, b, max(test['proba'][i])) for i,(a,b) in enumerate(zip(test['real'],test['pred'])) if a!=b]
    errores.sort(key=lambda x:x[3],reverse=True)
    fig, axes=plt.subplots(1,5,figsize=(15,4))
    for ax in axes:ax.axis('off')
    for ax,(j,y,p,confianza) in zip(axes, errores[:5]):
        indice=grupos['test'][j]
        foto=Image.open(ds.samples[indice][0]).convert('RGB')
        ax.imshow(foto);ax.set_title(f'Real: {ETIQUETAS[y]}\nPred.: {ETIQUETAS[p]}\nConf.: {confianza:.0%}',fontsize=9)
    fig.suptitle('Errores de clasificación más confiados');fig.tight_layout()
    fig.savefig(base/'docs/figuras/errores.png',dpi=150);plt.close(fig)
    with (base/'eval/errores.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['imagen','real','predicho','confianza'])
        for j,y,p,conf in errores:w.writerow([ds.samples[grupos['test'][j]][0],ETIQUETAS[y],ETIQUETAS[p],f'{conf:.5f}'])
    modelo.eval().cpu()
    salida=base/'models/modelo_optimizado.pt'
    torch.jit.trace(modelo, torch.randn(1,3,160,160)).save(str(salida))
    print('Resultados de prueba: F1 macro',round(test['f1_macro'],4),'accuracy',round(test['accuracy'],4))
    print('Archivos:',base/'eval/resultados.json',salida)
    return resumen


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--destino',default='.')
    p.add_argument('--epocas',type=int,default=6)
    p.add_argument('--lote',type=int,default=32)
    p.add_argument('--datos',default=None)
    a=p.parse_args()
    ejecutar(a.destino,a.epocas,a.lote,a.datos)
