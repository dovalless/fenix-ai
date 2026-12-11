# HOY 2: streaming con disco temporal y ciencia

HOY 2 ya leía con streaming=True; ahora cambia dónde guarda la muestra y añade límites.

## Dónde se escribe

| Artefacto | Ubicación |
|---|---|
| Muestra JSONL comprimida | /content/Phoenix-AI-working/data/curated/stream_science_v2 |
| Corpus dividido, tokenizador e IDs | /content/Phoenix-AI-working/training/pipeline_v2/stream_science_v2 |
| Caché de las lecturas de esta celda | /content/phoenix_hf_cache |
| Revisiones, atribución, fichas y plan de reconstrucción | Drive/Phoenix-AI/training_metadata/stream_science_v2 |
| last.pt, best.pt y reportes | Drive/Phoenix-AI/training_persistent/stream_science_v2 |

Cada fuente guarda como máximo 8 MiB de registros serializados antes de comprimir.
El máximo global es 64 MiB. Estos límites corresponden a la muestra escrita, no a
los bytes de red ni a toda la caché de bibliotecas: Parquet puede leer bloques mayores.
No se descarga el dataset completo para preparar una tabla local.

## Ciencia

Se añadió allenai/ai2_arc, configuraciones ARC-Easy y ARC-Challenge, solo train.
La ficha oficial declara CC-BY-SA-4.0:
https://huggingface.co/datasets/allenai/ai2_arc

Contiene preguntas de ciencias escolares con opciones y respuesta correcta. El
colector conserva la condición publicada y atribución. No inventa explicaciones ni
usa test/validation para entrenar. No representa por sí solo ciencia avanzada.
SciQ y Natural Reasoning no se eligieron porque sus fichas consultadas declaran NC.

## Al reiniciar Colab

/content es temporal. Se guardan en Drive las revisiones y el plan para reconstruir
la misma muestra. Los gzip usan tiempo fijo para evitar diferencias de hash causadas
solo por la fecha. Las pruebas sintéticas verificaron la reconstrucción del paquete.
Las versiones de biblioteca también pueden afectar resultados: solo se reanuda un
checkpoint si los hashes y la configuración siguen coincidiendo.

Vuelve a montar Drive y ejecuta INICIO V2, HOY 2, PASO 5C y los pasos restantes.
El último checkpoint conserva optimizador y estado aleatorio; best.pt guarda solo
pesos/configuración de inferencia. Para ~39M parámetros, last+best ocupan alrededor
de 600 MiB; al guardar se necesita espacio temporal adicional. No se acumulan copias
de checkpoint por cada paso.

## Ejecución inmediata

Ejecuta HOY 2 actualizado y espera FUENTES LISTAS. Guarda la salida y ejecuta PASO 5C.
Las muestras no se copiarán a Drive. Los archivos antiguos y el derivado histórico
de HOY 1 no se borraron.

## Validación

17 pruebas sintéticas aprobadas para selección, filtros de licencia, ciencia,
presupuesto de bytes, reconstrucción y preparación del corpus. La descarga real
y entrenamiento siguen dependiendo de la ejecución en el runtime de Colab.
