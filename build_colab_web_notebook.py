"""Build the self-contained web notebook and append one export cell to the original."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parent
MODULE_NAMES=('phoenix_pipeline_v2.py','phoenix_selected_sources.py','phoenix_model_v2.py',
              'phoenix_training_readiness.py','phoenix_export_bundle.py','phoenix_portable_recovery.py')
SOURCES={name:(ROOT/name).read_text(encoding='utf-8') for name in MODULE_NAMES}
RUNTIME_SOURCE=(ROOT/'phoenix_colab_runtime.py').read_text(encoding='utf-8')
BOOTSTRAP='''from pathlib import Path
import importlib, sys, json
PORTABLE_SOURCES = '''+repr(SOURCES)+'''
MODULE_DIR = Path('/content/phoenix_portable_modules')
MODULE_DIR.mkdir(parents=True, exist_ok=True)
for name, source in PORTABLE_SOURCES.items():
    path = MODULE_DIR / name
    if not path.exists() or path.read_text(encoding='utf-8') != source:
        path.write_text(source, encoding='utf-8')
sys.path.insert(0, str(MODULE_DIR))
importlib.invalidate_caches()
import phoenix_pipeline_v2 as pipeline
import phoenix_selected_sources as sources
import phoenix_training_readiness as readiness
import phoenix_export_bundle as bundles
import phoenix_portable_recovery as recovery
for module in (pipeline, sources, readiness, bundles, recovery):
    importlib.reload(module)
print('Herramientas preparadas. No se necesita GPU para dataset ni tokenizador.')
'''

cells=[]
def md(source):cells.append(dict(cell_type='markdown',metadata={},source=source.splitlines(True)))
def code(source):
    ast.parse(source)
    cells.append(dict(cell_type='code',execution_count=None,outputs=[],metadata={},source=source.splitlines(True)))

md('''# Phoenix — dataset y tokenizador en Colab web

Abre este archivo en https://colab.research.google.com/ mediante **Archivo → Subir notebook**.
Ejecuta las celdas **1 a 8**, una detrás de otra. Para preparar datos usa **CPU**.
No necesita los archivos `.py` del PC: el código está incluido en este notebook.

Si ya exportaste tu trabajo desde VS Code, la celda 4 restaura el último ZIP de Drive y evita descargar otra vez.
Si no hay ZIP, obtiene muestras limitadas por streaming de las fuentes del proyecto.
Las fuentes son públicas: no hace falta introducir un token HF ni un token de GitHub.

**Resultado:** corpus con train/validation/test, fuentes y atribuciones, `tokenizer.json` entrenado,
IDs uint16 y un ZIP verificado en Drive. Es un piloto; no es un modelo ya entrenado,
un corpus universal ni una certificación legal. La capacidad de representar bytes de cualquier idioma
no demuestra que el futuro modelo comprenda ese idioma. Francés, alemán e italiano tienen poca cobertura.

Los datos y cachés de trabajo quedan en `/content` y desaparecen al terminar el runtime.
Solo se conservan metadatos pequeños y la exportación final en Drive.
El límite de muestreo es 64 MiB de registros serializados; las descargas internas, cachés y copias
de trabajo pueden ocupar más. Se evita descargar datasets completos mediante streaming.
''')
md('## 1. Instalar las dependencias necesarias')
code('''import importlib.util, subprocess, sys
required = {'datasets':'datasets', 'huggingface_hub':'huggingface_hub',
            'tokenizers':'tokenizers', 'numpy':'numpy'}
missing = [package for module, package in required.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', *missing])
print('Dependencias disponibles. No se cambia la instalacion de PyTorch.')
''')
md('## 2. Montar Drive y elegir las rutas')
code('''from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
DRIVE_PROJECT = Path('/content/drive/MyDrive/Phoenix-AI')
DRIVE_PROJECT.mkdir(parents=True, exist_ok=True)
LOCAL_ROOT = Path('/content/Phoenix-AI-working')
LOCAL_ROOT.mkdir(parents=True, exist_ok=True)
LOCAL_CACHE = Path('/content/phoenix_hf_cache')
SESSION = 'stream_science_v2'
METADATA_ROOT = DRIVE_PROJECT / 'training_metadata' / SESSION
PERSISTENT_ROOT = DRIVE_PROJECT / 'training_persistent' / SESSION
EXPORT_ROOT = DRIVE_PROJECT / 'exports'
# Para elegir un ZIP concreto, pega su ruta entre las comillas. Vacio = ultimo ZIP propio.
BUNDLE_PATH = ''
REUTILIZAR_ULTIMO_EXPORT = True
print('Drive:', DRIVE_PROJECT)
''')
md('## 3. Cargar las herramientas incluidas')
code(BOOTSTRAP)
md('## 4. Restaurar el ZIP existente o traer las muestras por streaming')
code('''if not Path('/content/drive/MyDrive').is_dir():
    raise RuntimeError('Ejecuta primero la celda 2 y autoriza el montaje de Drive.')
chosen = Path(BUNDLE_PATH) if BUNDLE_PATH else None
if chosen is None and REUTILIZAR_ULTIMO_EXPORT and EXPORT_ROOT.exists():
    candidates = list(EXPORT_ROOT.glob('Phoenix_dataset_tokenizer_*.zip'))
    chosen = max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None
RESTORED = chosen is not None
if RESTORED:
    if not chosen.is_file():
        raise FileNotFoundError(chosen)
    print('Restaurando:', chosen)
    RUN, SELECTED_PACKAGE, restored_modules = bundles.restore_bundle(chosen, LOCAL_ROOT)
    # Usa el codigo del mismo snapshot que produjo los artefactos restaurados.
    sys.path.insert(0, str(restored_modules))
    for name in ('phoenix_pipeline_v2','phoenix_selected_sources','phoenix_training_readiness','phoenix_model_v2'):
        sys.modules.pop(name, None)
    pipeline = importlib.import_module('phoenix_pipeline_v2')
    sources = importlib.import_module('phoenix_selected_sources')
    readiness = importlib.import_module('phoenix_training_readiness')
    PORTABLE_SOURCES = {p.name:p.read_text(encoding='utf-8') for p in restored_modules.glob('*.py')}
else:
    SELECTED_PACKAGE = sources.collect_selected(LOCAL_ROOT, package=SESSION,
        metadata_root=METADATA_ROOT, cache_dir=LOCAL_CACHE)
    RUN = None
print('Fuentes seleccionadas:', SELECTED_PACKAGE)
''')
md('## 5. Preparar el corpus y comprobar su integridad')
code('''if RESTORED:
    corpus_report = pipeline.check_artifact(RUN, 'corpus')[1]
else:
    RUN, corpus_report = sources.activate_selected(SELECTED_PACKAGE, pipeline,
        persistent_root=PERSISTENT_ROOT)
print('Dataset:', RUN / 'corpus')
print('Documentos:', corpus_report['counts'])
print('Un test interno de estas fuentes no sustituye una evaluacion externa independiente.')
''')
md('## 6. Entrenar el tokenizador en CPU — solo usa train')
code('''tokenizer_report = pipeline.tokenizer_stage(RUN)
print('Vocabulario:', tokenizer_report['vocab_size'])
print('Pruebas de recuperacion exacta de texto:', tokenizer_report['roundtrip_probes'])
print('Tokenizador:', RUN / 'tokenizer/tokenizer.json')
''')
md('## 7. Crear los IDs y verificar que los datos están listos')
code('''token_report = pipeline.tokenize_stage(RUN)
ready_report = readiness.training_readiness(RUN, pipeline)
print('Los datos pueden prepararse sin GPU. La celda 9 de entrenamiento es opcional.')
''')
md('## 8. Guardar dataset y tokenizador reales en Drive')
code('''if not Path('/content/drive/MyDrive').is_dir():
    raise RuntimeError('Drive no esta montado. Ejecuta la celda 2.')
EXPORTED_ZIP = bundles.export_bundle(RUN, SELECTED_PACKAGE, EXPORT_ROOT, PORTABLE_SOURCES)
print('PREPARACION TERMINADA. Conserva el ZIP y este notebook en Drive.')
print('Para descargar el ZIP al PC, ejecuta en otra celda:')
print('from google.colab import files; files.download(str(EXPORTED_ZIP))')
''')
md('''## 9. Opcional: entrenar el piloto cuando Colab web disponga de GPU

Primero guarda el ZIP en la celda 8. Después elige **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU**.
Si se reinicia el runtime, ejecuta de nuevo las celdas 1–8: restauran tu exportación.
Ejecuta la siguiente celda solo cuando quieras iniciar el entrenamiento del modelo.
El código no puede asignar una GPU ni cambiar tu cuota de Colab. No instales CUDA para corregir un runtime CPU.
''')
code(RUNTIME_SOURCE+'''
import shutil, subprocess, torch
print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda)
if shutil.which('nvidia-smi'):
    subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], check=True)
if not torch.cuda.is_available():
    raise RuntimeError('Este runtime no expone CUDA. El dataset y el tokenizador ya estan guardados; selecciona GPU en Colab web.')
if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive')
missing = [name for name in ('numpy','tokenizers') if importlib.util.find_spec(name) is None]
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', *missing])
selected_archive = globals().get('BUNDLE_PATH') or globals().get('chosen') or globals().get('EXPORTED_ZIP')
RUN, pipeline, model_module, TRAINING_ARCHIVE = restore_training_runtime(archive=selected_archive)
model_module.smoke_test()
pipeline.train_stage(RUN)
print('Checkpoints:', pipeline.checkpoint_directory(RUN))
''')
md('''## 10. Opcional: evaluación y generación después de entrenar

La pérdida del test mide este piloto; no demuestra todavía calidad general, eficiencia en ARM,
ventaja sobre otros modelos ni acceso a información actualizada de internet.
''')
code('''test_report = pipeline.evaluate_stage(RUN)
demo_report = pipeline.demo_stage(RUN, prompt='Usuario: Explica que es la energia.\\nAsistente:', max_new_tokens=64)
print(test_report)
print(demo_report)
''')

notebook=dict(cells=cells,metadata=dict(colab=dict(name='Phoenix_Colab_Web.ipynb'),
    kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python',version='3')),nbformat=4,nbformat_minor=5)
for index,cell in enumerate(cells):cell['id']=f'phoenix-web-{index:02d}'
web_path=ROOT/'Phoenix_Colab_Web.ipynb'
if web_path.exists():
    old_web_bytes=web_path.read_bytes()
    old_web=json.loads(old_web_bytes.decode('utf-8'))
    prior_by_id={c.get('id'):c for c in old_web['cells']}
    for cell in notebook['cells']:
        prior=prior_by_id.get(cell.get('id'))
        if prior and prior.get('source')==cell['source']:
            cell.update(prior)
    new_web_bytes=json.dumps(notebook,ensure_ascii=False,indent=1).encode('utf-8')
    if new_web_bytes!=old_web_bytes:
        web_backup=ROOT/'notebook_backups'/('before_runtime_loader_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'.ipynb')
        web_backup.parent.mkdir(exist_ok=True)
        web_backup.write_bytes(old_web_bytes)
        if web_path.read_bytes()!=old_web_bytes:raise RuntimeError('El notebook web cambio durante la edicion.')
        web_path.write_bytes(new_web_bytes)
else:
    web_path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')

original=ROOT/'Phoenix_AI_Training_01_ipynb_ (2).ipynb'
raw=original.read_bytes()
old=json.loads(raw.decode('utf-8'))
marker='# EXPORTAR DATASET Y TOKENIZADOR A DRIVE — PORTABLE V1'
export_code=marker+'\n'+BOOTSTRAP+'''
# Recupera un cambio de runtime sin exigir GPU ni iniciar entrenamiento del modelo.
if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive')
RUN_TO_EXPORT, PACKAGE_TO_EXPORT, restored_modules, recovery_mode = recovery.recover_prepared(
    Path('/content/Phoenix-AI-working'), Path('/content/drive/MyDrive/Phoenix-AI'),
    'stream_science_v2', pipeline, sources, bundles)
if restored_modules is not None:
    PORTABLE_SOURCES = {p.name:p.read_text(encoding='utf-8') for p in restored_modules.glob('*.py')}
EXPORTED_ZIP = bundles.export_bundle(RUN_TO_EXPORT, PACKAGE_TO_EXPORT,
    Path('/content/drive/MyDrive/Phoenix-AI/exports'), PORTABLE_SOURCES)
RUN = RUN_TO_EXPORT
print('Modo de recuperacion:', recovery_mode)
print('Ahora abre Phoenix_Colab_Web.ipynb en Colab web. La celda 4 restaura este ZIP.')
'''
ast.parse(export_code)
newcell=dict(cell_type='code',execution_count=None,outputs=[],metadata={},
    id='phoenix-export-portable-v1',source=export_code.splitlines(True))
existing=next((i for i,c in enumerate(old['cells']) if ''.join(c.get('source',[])).startswith(marker)),None)
if existing is None:old['cells'].append(newcell)
elif old['cells'][existing].get('source')!=newcell['source']:old['cells'][existing]=newcell
newbytes=json.dumps(old,ensure_ascii=False,indent=1).encode('utf-8')
if newbytes!=raw:
    backup=ROOT/'notebook_backups'/('before_portable_export_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'.ipynb')
    backup.parent.mkdir(exist_ok=True)
    backup.write_bytes(raw)
    if original.read_bytes()!=raw:raise RuntimeError('El notebook cambio mientras se editaba; se conserva el original.')
    original.write_bytes(newbytes)
    print('Backup:',backup.name)
print('Notebook web creado:',len(cells),'celdas; original con exportacion al final.')
