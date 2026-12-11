# Hallazgos de la salida guardada del PASO 5A

Salida revisada: ejecución 20 del notebook original.

## Cantidades del lote seleccionado

| Idioma | Documentos |
|---|---:|
| Alemán | 22.723 |
| Inglés | 63.850 |
| Español | 46.812 |
| Francés | 22.622 |
| Italiano | 22.083 |
| Japonés | 19.893 |
| Portugués | 22.055 |
| Chino | 20.474 |
| Total | 240.512 |

La salida cuenta 217.772 registros sin url/source_url en los archivos procesados.
Esto no prueba que el contenido esté prohibido; sí limita atribución y auditoría
a nivel de documento. La matriz PENDING fue creada por el proyecto y no representa
un rechazo de los proveedores de datos.

## Problemas concretos

1. Hay 44.904 documentos ingleses etiquetados como FineWeb-2 processed cuyo archivo
   de entrada declara HuggingFaceFW/fineweb. Es un error de clasificación del
   limpiador; conservar el origen original y corregir solo en un derivado nuevo.
2. La carpeta inglesa contiene 11.406 registros etiquetados Unidentified. Los
   metadatos de entrada muestran FineWeb-Edu y FineWeb entre sus fuentes. La salida
   impresa no desglosa esos 11.406 por archivo; revisar source_evidence.json antes
   de asignar cantidades a una fuente concreta.
3. Los ocho archivos mezclan fuentes y licencias. Una licencia tomada de su primera
   línea no describe todo el archivo. No aprobar por nombre de archivo o idioma.
4. Las cadenas unknown y dataset-level license no contienen condiciones concretas.
5. Los textos originales conservados en Drive son los puntos de partida para
   recuperar metadatos. No borrarlos ni reemplazar sus etiquetas durante la revisión.

## Fuentes y documentos oficiales consultados

- FineWeb: https://huggingface.co/datasets/HuggingFaceFW/fineweb
- FineWeb-2: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2
- FineWiki: https://huggingface.co/datasets/HuggingFaceFW/finewiki/blob/main/README.md
- Common Corpus: https://huggingface.co/datasets/PleIAs/common_corpus/blob/main/README.md
- FineMath: https://huggingface.co/datasets/HuggingFaceTB/finemath/blob/main/README.md
- OpenWebMath: https://huggingface.co/datasets/open-web-math/open-web-math

Las fichas actuales documentan la publicación actual. No demuestran por sí solas
la revisión exacta usada al descargar ni sustituyen las condiciones por documento.
FineWiki describe su adaptación bajo CC BY-SA 4.0. Common Corpus ofrece licencias
y procedencia por registro. Revisar las condiciones completas de cada fuente,
sin inferir certificación automática del corpus combinado.

## Siguiente trabajo

Preparar un derivado con clasificación de origen corregida, conservar los metadatos
originales, agrupar registros por fuente y licencia, y registrar evidencia para el
subconjunto elegido. Resolver esos campos antes de volver a preparar los splits.
El entrenamiento y los datos originales no se modificaron en esta revisión.
