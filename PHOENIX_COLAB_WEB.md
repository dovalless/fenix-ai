# Continuar en Colab web

## Si fallan tanto authenticate_user como drive.mount

Un error `credential propagation was unsuccessful` en ambas llamadas indica que la autorizacion de Google falla antes de acceder al proyecto. No demuestra agotamiento de cuota de GPU. Para continuar existe **Phoenix_Colab_Sin_Drive.ipynb**, que no llama a ninguna de esas funciones.

Descarga desde Drive web el ZIP del dataset que ya exportaste, abre ese notebook nuevo en Colab web, selecciona GPU y ejecuta sus celdas 1-5. En la celda 2 sube el ZIP del PC. Crea una sesion local separada y conserva los bytes del corpus, tokenizador e IDs. El original y los archivos de Drive permanecen intactos. La GPU sigue dependiendo de la disponibilidad y los limites de Colab.

Los checkpoints de esta alternativa son temporales: descarga el backup con la celda 5 antes de cerrar la sesion. Para guardarlo a mitad del entrenamiento, interrumpe la celda 4 y ejecuta la 5. En una sesion futura puedes subir ese backup en la celda 2 para reanudar el ultimo checkpoint completo. Esta alternativa no trae automaticamente checkpoints existentes de Drive.

El archivo que debes subir es **Phoenix_Colab_Web.ipynb**. Es independiente: incluye el codigo Python necesario. No subas el notebook antiguo para este flujo.

## 1. Guardar el trabajo que ya ejecutaste en CPU

En `Phoenix_AI_Training_01_ipynb_ (2).ipynb`, ve hasta la ultima celda:

`EXPORTAR DATASET Y TOKENIZADOR A DRIVE — PORTABLE V1`

Ejecutala en el kernel CPU. Conservamos las 138 celdas anteriores y sus salidas. La celda reutiliza las etapas presentes; si faltan, busca un ZIP compatible en Drive y lo restaura. Si tampoco hay ZIP, instala las dependencias que falten y reconstruye las muestras y el tokenizador en CPU. No entrena el modelo. Verifica las etapas y guarda:

```text
Mi unidad/Phoenix-AI/exports/Phoenix_dataset_tokenizer_<identificador>.zip
Mi unidad/Phoenix-AI/exports/Phoenix_<identificador>_tokenizer.json
```

El ZIP incluye fuentes seleccionadas con atribuciones y evidencias, corpus separado, tokenizador entrenado, IDs y codigo. No incluye pesos del modelo, caches ni claves. La comprobacion SHA-256 detecta modificaciones; no es certificacion legal.

Si esa sesion ya perdio los archivos de `/content`, la celda de exportacion puede reconstruirlos usando las revisiones persistidas en Drive. Compara los hashes de las fuentes reconstruidas con la muestra anterior, cuando su politica esta disponible. Si difieren, se detiene y guarda `reconstruction_comparison.json`; no sustituye el corpus anterior. Una reconstruccion puede tardar y necesita internet. Tambien puedes continuar directamente con el notebook nuevo en Colab web.

## 2. Abrir el archivo nuevo

1. Abre https://colab.research.google.com/ con la misma cuenta de Drive.
2. Usa **Archivo → Subir notebook** y elige `Phoenix_Colab_Web.ipynb` del PC.
3. Selecciona CPU para preparar el dataset y el tokenizador.
4. Ejecuta las celdas numeradas **1 a 8**, en orden, sin saltos. Autoriza Drive cuando aparezca la ventana.
5. La celda 4 busca tu ultimo ZIP en `Phoenix-AI/exports`. Si existe, lo restaura y comprueba; si no existe, trae muestras mediante streaming. Para elegir otro ZIP, cambia `BUNDLE_PATH` en la celda 2.
6. La celda 8 guarda el resultado real en Drive. Espera a ver **PREPARACION TERMINADA**.

La celda 2 incluye el comando de montaje:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Para descargar el ZIP final al PC despues de la celda 8:

```python
from google.colab import files
files.download(str(EXPORTED_ZIP))
```

Para comprobar el tokenizador despues de la celda 6:

```python
from tokenizers import Tokenizer
tok = Tokenizer.from_file(str(RUN / 'tokenizer/tokenizer.json'))
texto = 'Hola, ciencia y programacion. Hello. 中文。日本語。'
ids = tok.encode(texto).ids
assert tok.decode(ids) == texto
print('Vocabulario:', tok.get_vocab_size())
print('IDs:', ids)
print('Texto recuperado:', tok.decode(ids))
```

No hacen falta tokens de Hugging Face ni GitHub para estas fuentes publicas. No pegues claves en el notebook.

## 3. Entrenar despues con GPU

El dataset y el tokenizador funcionan en CPU. Entrenar el modelo es una etapa distinta.

Guarda primero el ZIP con la celda 8. En Colab web usa **Entorno de ejecucion → Cambiar tipo de entorno de ejecucion → GPU**. Si tu interfaz esta en ingles: **Runtime → Change runtime type → GPU**. Si se reinicia el entorno, vuelve a ejecutar 1–8 para restaurar el ZIP.

La celda **9** comprueba CUDA, prueba el modelo y lanza el piloto con `pipeline.train_stage(RUN)`. No la ejecutes hasta querer entrenar. Colab controla la disponibilidad de GPU y las cuotas; instalar paquetes no asigna una GPU. La celda **10** evalua y genera texto despues del entrenamiento.

La celda 9 actualizada carga el codigo y los datos verificados del ZIP de Drive por su ruta exacta. Esto permite recuperar `phoenix_model_v2.py` aunque el nuevo kernel haya perdido sus rutas de importacion. Las copias subidas anteriormente a Colab no se actualizan cuando editamos el archivo local.

Si una copia anterior muestra `ModuleNotFoundError: No module named 'phoenix_model_v2'`, puedes repararla sin repetir el muestreo: sube `phoenix_colab_runtime.py` desde el PC y ejecuta en una celda del mismo notebook GPU:

```python
from google.colab import files, drive
_ = files.upload()  # Selecciona phoenix_colab_runtime.py
%run phoenix_colab_runtime.py
drive.mount('/content/drive')
RUN, pipeline, model_module, _ = restore_training_runtime()
```

Cuando muestre `Modulo del modelo cargado` y `Sesion lista`, vuelve a ejecutar la celda 9. El reparador restaura el ZIP y carga modulos; no inicia entrenamiento.

Los checkpoints van a `Mi unidad/Phoenix-AI/training_persistent/stream_science_v2/checkpoints/`. El ZIP de dataset no contiene esos pesos. El entrenamiento reanuda el checkpoint propio si su configuracion coincide.

## Estado verificado antes de este traslado

Las salidas guardadas del notebook original muestran 14.012 registros seleccionados; 13.473 train, 269 validation y 255 test despues de excluir 15 prefijos duplicados. El tokenizador tiene 32.768 entradas y paso 8 pruebas de recuperacion exacta. Hay 2.041.835 tokens train, 43.002 validation y 38.155 test. No hay un entrenamiento GPU terminado en esas salidas.

Es un piloto con ciencias, matematicas, codigo, instrucciones y traduccion. Hay poca cobertura en frances, aleman e italiano; todavia falta ampliar y evaluar para las capacidades generales buscadas. La representacion por bytes no demuestra comprension de todos los idiomas. Tampoco se han demostrado aun eficiencia ARM, calidad competitiva ni acceso a internet.

Se probaron localmente 5 casos de exportacion/restauracion, 5 casos de recuperacion y 4 casos de carga de modulos desde ZIP con datos sinteticos y etapas simuladas. Cubren archivos alterados, rutas invalidas, recreacion de la carpeta temporal, cambios de muestra, importaciones antiguas y proteccion de archivos existentes. El notebook nuevo se comprobo sintacticamente. Su ejecucion real en Colab requiere abrirlo en tu cuenta; no hay un kernel remoto ni Drive conectados al agente en esta sesion.
