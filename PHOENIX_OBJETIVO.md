# Objetivo de Phoenix AI

## Alcance solicitado

Asistente general multilingüe: conversación, traducción, programación, ciencia,
literatura, redacción y matemáticas. Entrenamiento en GPU; inferencia en CPU x86-64
y ARM64. Información actualizada mediante recuperación de documentos y búsqueda.

Este archivo documenta el objetivo; no modifica arquitectura, notebook, datos ni pesos.

## Idiomas

- Primera evaluación: español, inglés, portugués, francés, alemán, italiano,
  chino y japonés, que ya aparecen en el corpus.
- Medir por separado traducción y calidad de respuesta en cada idioma.
- Para un idioma sin evaluación suficiente, identificar la limitación y ofrecer
  traducción asistida por una herramienta o modelo adicional compatible.
- No presentar detección de idioma o tokenización como prueba de comprensión.

## Capacidades y evidencia

| Capacidad | Evidencia necesaria |
|---|---|
| Conversación y redacción | Instrucciones, coherencia, revisión humana ciega |
| Traducción | Pares paralelos reservados y revisión de hablantes |
| Programación | Soluciones que pasan pruebas funcionales aisladas |
| Matemáticas | Respuestas verificables y pruebas por dificultad |
| Ciencia | Exactitud con fuentes y reconocimiento de incertidumbre |
| Literatura | Comprensión, análisis, estilo y coherencia de textos largos |
| Actualidad | Búsqueda, fecha de consulta y citas que respaldan la respuesta |

## Arquitectura y tamaño

El candidato de 39.330.304 parámetros se conserva como piloto y referencia.
No se ha demostrado que cumpla el alcance general. Comparar configuraciones
mayores según presupuesto de entrenamiento, RAM y resultados por tarea.
No fijar una arquitectura final por cantidad de parámetros solamente.
No sustituir el entrenamiento desde cero por pesos de terceros sin una decisión explícita.

## Trabajo previo al entrenamiento completo

1. Seleccionar un corpus concreto, con derechos y procedencia documentados.
2. Comprobar hashes y conservar la procedencia al preparar registros.
3. Separar entrenamiento, validación y prueba evitando duplicados similares.
4. Medir cobertura por idioma, dominio, fuente y tokens.
5. Añadir datos paralelos de traducción, código con pruebas, matemáticas,
   ciencia, literatura y ejemplos de seguimiento de instrucciones.
6. Corregir los pasos 5–9: selección explícita de versiones, tokenizador con
   cobertura completa de bytes, recuperación reproducible y presupuesto por tokens.
7. Preentrenar, ajustar para instrucciones y evaluar capacidades por separado.
8. Implementar generación con caché KV y probar exportación antes de invertir
   en el entrenamiento final de una arquitectura personalizada.
9. Comparar FP32/FP16/INT8/INT4 según soporte real del dispositivo.
10. Evaluar en una CPU x86-64 y un dispositivo ARM64 identificados.

## Demostración empresarial

Publicar configuración, presupuesto de tokens, fuentes autorizadas, resultados
por tarea e idioma, memoria máxima, tiempo al primer token, tokens generados por
segundo y energía por respuesta cuando se pueda medir. Informar degradación al
cuantizar y dependencias de red. La investigación propia debe demostrar mejoras
frente a referencias y trabajos anteriores con experimentos reproducibles.

## Límites del compromiso

No prometer comprensión de todos los idiomas, exactitud universal, conservación
perfecta de calidad al comprimir ni novedad científica antes de demostrarla.
La aprobación automática del limpiador no certifica los derechos del corpus.
