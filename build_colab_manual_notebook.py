"""Create a separate self-contained notebook for uploaded ZIPs, without Drive auth."""
import ast
import json
from pathlib import Path

root=Path(__file__).resolve().parent
cells=[]
def md(text):cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(True)))
def code(text):
    ast.parse(text)
    cells.append(dict(cell_type='code',execution_count=None,outputs=[],metadata={},source=text.splitlines(True)))

md('''# Phoenix — continuar con tu ZIP sin montar Drive

Esta alternativa evita el fallo de autorizacion de Drive. No solicita credenciales de Google ni asigna una GPU.
Necesitas poder conectar un runtime de Colab; para entrenar, selecciona GPU en su menu.

Descarga desde https://drive.google.com/ el archivo de **Mi unidad/Phoenix-AI/exports/**:
`Phoenix_dataset_tokenizer_c10fee2db1e4d6e7.zip` (13,79 MiB segun la exportacion completada).
Abre este notebook en Colab web y ejecuta **1–5** en orden.

El corpus, tokenizador y los IDs existentes se conservan sin volver a entrenarlos. Se crea otra sesion local
con configuracion y manifiestos derivados: el original permanece intacto. Esta sesion no importa checkpoints antiguos de Drive.

**Persistencia:** los checkpoints se guardan en el disco temporal de Colab. Ejecuta la celda 5 y descarga el backup
antes de cerrar la sesion. Si quieres guardar durante el entrenamiento, interrumpe la celda 4 y ejecuta la 5;
al volver a ejecutar la 4 se reanuda desde el ultimo checkpoint completado (hay guardado en el paso 1 y cada 100 pasos).
Una desconexion que elimine el runtime antes de descargar el backup puede perder avances.
Puedes subir un backup propio en la celda 2 de una sesion futura para reanudar.
''')
md('## 1. Preparar dependencias y comprobar el entorno')
code('''import importlib.util, subprocess, sys
missing = [name for name in ('numpy','tokenizers') if importlib.util.find_spec(name) is None]
if missing:
    subprocess.check_call([sys.executable,'-m','pip','install','--quiet',*missing])
import torch
print('PyTorch:',torch.__version__,'| CUDA:',torch.version.cuda)
print('GPU disponible:',torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:',torch.cuda.get_device_name(0))
else:
    print('Puedes restaurar datos en CPU. Para entrenar en la celda 4 necesitas seleccionar GPU.')
''')
md('## 2. Subir el ZIP del dataset o un backup propio de esta alternativa')
code('''from pathlib import Path
from google.colab import files
uploaded = files.upload()
names = [name for name in uploaded if name.lower().endswith('.zip')]
if len(names)!=1:
    raise RuntimeError('Selecciona exactamente un ZIP: el dataset exportado o tu backup manual propio.')
UPLOADED_ZIP = Path(names[0]).resolve()
del uploaded
print('ZIP recibido:',UPLOADED_ZIP)
''')
md('## 3. Verificar el ZIP, cargar el modelo y crear la sesion local')
helpers=(root/'phoenix_colab_runtime.py').read_text(encoding='utf-8')+'\n'+(root/'phoenix_manual_training.py').read_text(encoding='utf-8')
code(helpers+'''
DATASET_ZIP, PREVIOUS_BACKUP = dataset_from_upload(UPLOADED_ZIP,Path('/content/phoenix_manual_uploads'))
ORIGINAL_RUN, pipeline, model_module, _ = restore_training_runtime(archive=DATASET_ZIP)
RUN = prepare_local_session(ORIGINAL_RUN,pipeline)
if PREVIOUS_BACKUP is not None:
    restore_local_checkpoints(PREVIOUS_BACKUP,RUN)
print('LISTO PARA ENTRENAR. No se ha llamado a Drive ni iniciado entrenamiento.')
''')
md('## 4. Entrenar o reanudar el piloto con GPU')
code('''import torch
if not torch.cuda.is_available():
    raise RuntimeError('El runtime actual es CPU. Elige GPU en Colab antes de entrenar; si se reinicia, ejecuta 1-3 de nuevo.')
model_module.smoke_test()
BEST_CHECKPOINT = pipeline.train_stage(RUN)
print('Entrenamiento terminado. Ejecuta AHORA la celda 5 para descargar el backup.')
''')
md('## 5. Descargar un backup completo de los checkpoints guardados')
code('''from google.colab import files
BACKUP_ZIP = save_local_backup(RUN,DATASET_ZIP,Path('/content/phoenix_manual_exports'))
files.download(str(BACKUP_ZIP))
print('Comprueba que la descarga al PC termino. Puedes subir ese backup en la celda 2 para reanudar.')
''')
md('''## 6. Opcional: evaluar y generar despues del entrenamiento

Es un piloto de unas 39 millones de parametros. Estos resultados no certifican calidad general ni eficiencia ARM.
''')
code('''test_report = pipeline.evaluate_stage(RUN)
demo_report = pipeline.demo_stage(RUN,prompt='Usuario: Explica que es la energia.\\nAsistente:',max_new_tokens=64)
print(test_report)
print(demo_report)
''')
for i,cell in enumerate(cells):cell['id']='phoenix-manual-'+str(i)
notebook=dict(cells=cells,metadata=dict(colab=dict(name='Phoenix_Colab_Sin_Drive.ipynb'),
    kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),
    nbformat=4,nbformat_minor=5)
destination=root/'Phoenix_Colab_Sin_Drive.ipynb'
destination.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
print('Creado:',destination.name,'| celdas de codigo:',sum(c['cell_type']=='code' for c in cells))
