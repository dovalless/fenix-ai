# Selección de fuentes para HOY 2

Actualización: el modo vigente es streaming con disco temporal de Colab y añade
ARC para ciencias. Consulta PHOENIX_STREAMING_CIENCIA.md para rutas y límites.
Las cuotas de filas indicadas abajo siguen siendo máximos por fuente, sujetos a
un límite adicional de 8 MiB serializados por fuente y 64 MiB globales.

Se retiró el formulario. La selección documental automatizada se limita a un
registro fijo de proveedores y no modifica las revisiones pendientes del corpus antiguo.

| Fuente oficial | Contenido | Condición publicada | Máximo inicial |
|---|---|---|---:|
| CohereLabs/aya_dataset | Instrucciones en ocho idiomas objetivo | Apache-2.0 | 16.000 |
| openai/gsm8k | Problemas matemáticos con solución | MIT | 7.473 |
| nvidia/OpenCodeGeneticInstruct | Instrucciones y soluciones Python | CC-BY-4.0 | 5.000 |
| google-research-datasets/mbpp | Problemas Python con pruebas | CC-BY-4.0 | 374 |
| google/smol | Traducción, configuraciones SmolSent disponibles | CC-BY-4.0 | 2.100 |
| PleIAs/common_corpus | Texto general y cultural | Solo registros CC0 explícitos con identificador | 2.000 |

Máximo total: 32.947 ejemplos. Las cantidades reales pueden ser menores por filtros,
disponibilidad, duplicados o errores de conexión. La cobertura de ciencia/literatura
no se certifica por el nombre del dataset; debe medirse sobre la muestra descargada.

## Fuentes verificadas

- https://huggingface.co/datasets/CohereLabs/aya_dataset
- https://huggingface.co/datasets/openai/gsm8k
- https://huggingface.co/datasets/nvidia/OpenCodeGeneticInstruct
- https://huggingface.co/datasets/google-research-datasets/mbpp
- https://huggingface.co/datasets/google/smol
- https://huggingface.co/datasets/PleIAs/common_corpus

La celda vuelve a comprobar la licencia publicada por el proveedor, fija su revisión
y guarda README, archivos LICENSE/NOTICE disponibles, atribuciones y hashes. Si la
licencia cambia o la fuente no cumple el filtro, se omite y se registra la causa.
Para Common Corpus se comprueba la declaración CC0 del registro; no basta con que
la ficha general describa el corpus como abierto. No se infiere CC0 de Public Domain.

## Ejecución

1. Con Drive montado e INICIO V2 ejecutado, ejecuta HOY 2.
2. Guarda la salida. El paquete nuevo se crea en data/curated/selected_sources_v1.
3. Ejecuta PASO 5C para activar solo el paquete seleccionado.
4. Continúa con PASOS 6–10. PASO 8 requiere GPU.

Las fuentes son públicas; la celda usa token=False para evitar llamadas a Colab Secrets.
No necesita GITHUB_TOKEN. El token HF tampoco es obligatorio para esta selección;
si un servicio limita el acceso, la causa queda en el reporte.

## Integridad y alcance

Solo se incorporan splits train de los proveedores. Las preguntas repetidas y
traducciones del mismo origen comparten un grupo para separar los conjuntos internos.
El código se analiza sintácticamente sin ejecutarlo. Las pruebas funcionales de MBPP
se conservan para una fase posterior en un entorno aislado.

Se conservan IDs de origen, revisión, configuración, índice de fila, hash de la fila
original, condiciones publicadas y texto transformado. No se descargan perfiles
demográficos de contribuyentes. Los registros de instrucciones mantienen mensajes
para un futuro ajuste de instrucciones; el piloto actual sigue siendo entrenamiento
de siguiente token y no debe presentarse como SFT completo con pérdida solo de respuesta.

La selección registra una política documental automatizada, sin inventar un revisor
humano ni marcar los archivos antiguos como aprobados. No equivale a certificación
legal de terceros o garantía de derechos sobre cualquier contenido subyacente.

## Verificación local

Siete pruebas específicas aprobaron: filtro CC0 estricto, idiomas de Aya, análisis
de código sin ejecución, formato de traducción, separación por pregunta, selección
por política y omisión por licencia cambiada. La prueba de descarga utilizó servicios
simulados; todavía falta ejecutar la descarga real en Colab y revisar su reporte.
