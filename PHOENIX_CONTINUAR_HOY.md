# Continuar con un piloto reproducible

En el notebook original busca CONTINUAR AQUÍ — DERIVADO POR FUENTE.

1. HOY 1 crea un derivado, conserva las etiquetas anteriores en metadatos, corrige
   el origen candidato y agrupa por fuente/licencia/idioma. Descarga solo fichas
   oficiales pequeñas y fija su revisión actual. No vuelve a descargar el corpus.
2. HOY 2 abre un formulario de revisión. Cada opción agrupa una fuente y licencia
   declarada en varios idiomas. Abre la ficha, revisa sus condiciones y las
   obligaciones de atribución. Deja pendiente lo que no puedas respaldar.
   Para registrar una decisión debes completar tu nombre, licencia verificada,
   enlace de evidencia y confirmación. Se guarda copia de la matriz anterior.
3. PASO 5C selecciona únicamente grupos revisados y prepara splits en una sesión
   independiente. Si un grupo revisado produce datos insuficientes en un split,
   el flujo se detiene con los originales conservados.
4. Continúa con los PASOS 6–10 que aparecen inmediatamente debajo: tokenizador,
   IDs binarios, entrenamiento piloto GPU, evaluación y generación con caché KV.

Si cambias el runtime de CPU a GPU se pierde la memoria de Python. En la nueva
sesión monta Drive, ejecuta INICIO V2 y vuelve a ejecutar HOY 1, HOY 2 y PASO 5C.
Los derivados ya completados se verifican y reutilizan; no se cambian las
decisiones registradas. Los checkpoints del piloto se reanudan desde la sesión
compatible. Los datos originales se conservan en Drive.

La matriz de revisión es editable; su hash inicial queda registrado como evidencia.
Los hashes de los shards y las fichas oficiales se comprueban al reutilizar el derivado.

## Qué se ha demostrado

Once pruebas locales sintéticas aprobadas para integridad, revisión, agrupación,
corrección de etiquetas, conservación de datos y conexión con el pipeline.
La prueba de motor ejecutada por el usuario en Colab pasó causalidad, caché KV
y backprop. Aún no hay resultados de entrenamiento GPU de esta nueva secuencia.

## Qué no se puede prometer para hoy

El piloto no equivale a un modelo general multilingüe terminado ni una certificación
de derechos. Las fichas actuales no prueban la versión original descargada ni
resuelven por sí solas las condiciones de todos los documentos. La cuantización,
validación en ARM64 y mejora de calidad requieren experimentos adicionales.
