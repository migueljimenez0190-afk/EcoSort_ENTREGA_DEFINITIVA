# Caso sectorial: separación básica de residuos en Guadalajara

**Sector:** educación ambiental y clasificación preliminar de materiales en comercios y hogares.

**Problema:** clasificar visualmente distintos residuos es una tarea cotidiana cuya automatización puede apoyar materiales educativos y prototipos de separación.

**Usuario:** docentes, estudiantes y operadores de prototipos educativos. No es un equipo de clasificación industrial listo para producción.

**Propuesta:** imagen/cámara → modelo clasificador entrenado sobre TrashNet → material predominante, probabilidad y aviso de incertidumbre.

**Prueba funcional:** mostrar a la cámara una botella, lata, hoja de papel y cartón; registrar FPS y decisiones, incluyendo casos difíciles.

**Alcance:** seis materiales. No incluye múltiples objetos, detección por cajas ni identificación de marcas.
