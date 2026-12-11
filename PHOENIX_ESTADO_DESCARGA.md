# Estado verificado después de HOY 2

Fuente: salida guardada de HOY 2, ejecución 24 del notebook original.

| Fuente | Registros |
|---|---:|
| ARC (ciencias) | 3.369 |
| Aya (instrucciones multilingües) | 4.115 |
| GSM8K (matemáticas) | 3.961 |
| OpenCodeGeneticInstruct | 993 |
| MBPP | 374 |
| SMOL (traducción) | 1.200 |
| Total | 14.012 |

Muestra serializada: 31,75 MiB en el disco temporal de Colab. No es una medición
del total de caché ni del tráfico de red. Common Corpus fue omitido porque ninguna
fila recorrida cumplió todos los filtros CC0; no se sustituyó por licencias dudosas.
Los avisos de acceso sin token y SyntaxWarning no impidieron completar la descarga.
Los fragmentos Python se analizaron, no se ejecutaron.

Aya aportó fr=188, it=95, es=498, pt=1230, zh=677, ja=836, en=565 y de=26.
SMOL aportó 300 pares para cada destino es, ja, qu y ay. Esto no demuestra dominio
de esos idiomas ni traducción fiable en lenguas no evaluadas.

## Próxima ejecución

1. PASO 5C: preparar los conjuntos a partir del paquete seleccionado.
2. PASO 6: entrenar el tokenizador únicamente con train.
3. PASO 7: convertir a IDs y medir los tokens por idioma.
4. PASO 7B: verificar integridad, rangos de IDs, cobertura y disponibilidad de GPU.
5. PASO 8: ejecutar el piloto en GPU.
6. PASOS 9–10: medir pérdida y generación CPU del checkpoint.

No hace falta repetir HOY 2 dentro del mismo runtime mientras los datos temporales
siguen disponibles. Al cambiar de runtime se deben reconstruir usando las revisiones
guardadas, y verificar coincidencia antes de reanudar checkpoints.

## Relación con el objetivo general

Los 14.012 ejemplos permiten validar la ingeniería del piloto. La cobertura de
alemán es reducida; literatura, redacción extensa y ciencia avanzada todavía no
tienen cobertura demostrada. El objetivo sigue siendo una IA general multilingüe,
entrenada en GPU y evaluada en CPU x86 y ARM64, con búsqueda de información actual.
Ampliar y equilibrar el corpus requiere otra fase documentada; no se presentará este
piloto de 39M parámetros como si ya cumpliera ese objetivo.
