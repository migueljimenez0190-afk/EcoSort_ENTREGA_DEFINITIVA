# Revisión visual de 20 imágenes del dataset

Se examinó el mosaico generado en `docs/figuras/auditoria20.png`, contrastando cada fotografía con su etiqueta pública. La revisión se limita a características visibles; no implica inspección física del material.

**Resultado:** 18 etiquetas visualmente compatibles; 2 imágenes ambiguas (3 y 7), sin cambios arbitrarios en sus etiquetas. La comparación modelo/dataset presenta 5 errores.

| N.º | Etiqueta del dataset | Predicción | Revisión visual | Observación |
|---|---|---|---|---|
| 1 | Plástico | Basura mixta | compatible | Envase plástico opaco |
| 2 | Papel | Papel | compatible | Impreso de papel |
| 3 | Papel | Basura mixta | dudosa | Material traslúcido y arrugado; la fotografía no permite distinguir papel de plástico |
| 4 | Plástico | Plástico | compatible | Empaque plástico transparente |
| 5 | Plástico | Basura mixta | compatible | Recipiente de plástico, imagen desenfocada |
| 6 | Cartón | Cartón | compatible | Caja de cartón |
| 7 | Vidrio | Vidrio | dudosa | Envase blanco; el material de la pared no se distingue con certeza |
| 8 | Plástico | Plástico | compatible | Tapa plástica naranja |
| 9 | Metal | Metal | compatible | Lata metálica |
| 10 | Cartón | Cartón | compatible | Caja de cartón roja |
| 11 | Metal | Metal | compatible | Lata metálica |
| 12 | Vidrio | Metal | compatible | Botella de vidrio con tapón |
| 13 | Papel | Basura mixta | compatible | Papel impreso arrugado |
| 14 | Papel | Papel | compatible | Sobres de papel |
| 15 | Vidrio | Vidrio | compatible | Frasco transparente de vidrio |
| 16 | Metal | Metal | compatible | Lámina de aluminio arrugada |
| 17 | Vidrio | Vidrio | compatible | Botella de vidrio |
| 18 | Plástico | Plástico | compatible | Botella de plástico |
| 19 | Cartón | Cartón | compatible | Cartón corrugado |
| 20 | Papel | Papel | compatible | Papel impreso |

**Limitación:** la clase material de los ejemplos ambiguos requiere verificación física o evidencia de origen adicional.
