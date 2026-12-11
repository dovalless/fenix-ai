# Ejecución de las celdas corregidas

Usa Phoenix_AI_Training_01_ipynb_ (2).ipynb. Busca **PHOENIX PIPELINE V2 — INICIO**
y ejecuta ese bloque de arriba hacia abajo. Las 122 celdas anteriores y sus
resultados se conservaron. La versión anterior del notebook está en notebook_backups.

1. INICIO V2: reúne preparación, configuración y prueba del motor en una sola celda.
   Importa PyTorch del runtime, instala NumPy/tokenizers solo si faltan y escribe los
   módulos en el disco temporal de Colab. Fija el lote y matriz explícitos y crea la
   sesión general_pilot_v2; para cambiar configuración usa otro nombre de sesión.
   Comprueba causalidad, caché KV y gradientes con pesos sintéticos, sin leer corpus.
   Espera el mensaje INICIO V2 COMPLETADO antes de ejecutar los pasos siguientes.
4. PASO 5: verifica evidencias y hashes solo de los archivos seleccionados y prepara
   los splits conservando todos los metadatos. Con permisos pendientes se detiene.
5. PASO 6: entrena BPE únicamente con train y comprueba roundtrip multilingüe.
6. PASO 7: prepara IDs binarios y conteos por idioma, sin publicar artefactos parciales.
7. PASO 8: entrena un piloto GPU; recupera el último checkpoint compatible, con estado
   de optimizador, scaler y generadores aleatorios. CUDA puede introducir diferencias
   numéricas: no se promete reproducibilidad exacta entre dispositivos.
8. PASO 9: evalúa test reservado y muestras por idioma; informa cobertura efectiva.
9. PASO 10: genera texto con caché KV en CPU y mide primer token y decodificación.

Corrección de inicio: los errores guardados engine/pipeline is not defined aparecieron
al ejecutar la prueba y el PASO 5 sin ejecutar antes la preparación. Se combinaron las
tres celdas iniciales y se añadieron comprobaciones de inicio en cada paso posterior.

Si aparece una carpeta .partial, no se considera una etapa completada. Conserva esa
carpeta para inspección y usa otra sesión al reiniciar la preparación. Los checkpoints
last.pt y best.pt pertenecen a la misma sesión; carga solo checkpoints propios y fiables.

## Validación realizada en este equipo

- Siete pruebas con datos sintéticos aprobadas: permisos pendientes, cambios de hash,
  configuración inmutable, JSON inválido, integridad de artefactos, separación de
  conjuntos y preservación de metadatos.
- Sintaxis revisada de las celdas nuevas y de los dos módulos incluidos.
- Las 122 celdas anteriores se compararon con la copia previa y son idénticas.
- Dos pruebas de integración del motor/entrenamiento están preparadas en
  test_phoenix_runtime_v2.py, pero no se ejecutaron aquí: faltan PyTorch, NumPy y
  tokenizers. El intento de instalar esas dependencias en un entorno aislado falló
  porque pip no encontró una distribución de torch.
- No hay herramienta conectada al kernel de VS Code/Colab en esta conversación.

## Alcance

Este piloto conserva aproximadamente el tamaño del candidato de 39M parámetros.
No cumple todavía por sí solo el objetivo de asistente general. Faltan enriquecimiento
por dominio, traducción paralela, ajuste de instrucciones, evaluación funcional/humana,
cuantización/exportación, mediciones de RAM/energía y ejecución real en ARM64.
La deduplicación implementada es normalizada exacta y por prefijo compartido de 400
caracteres; no garantiza eliminar todos los duplicados similares o semánticos.
La búsqueda web y las citas constituyen una capa posterior, no incluida en este piloto.
Una matriz de evidencia completada no equivale por sí sola a certificación legal.
