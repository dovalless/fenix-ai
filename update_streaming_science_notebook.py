import ast
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
p=root/'Phoenix_AI_Training_01_ipynb_ (2).ipynb'
before=p.read_bytes();nb=json.loads(before.decode('utf-8'))
pipeline_source=(root/'phoenix_pipeline_v2.py').read_text(encoding='utf-8')
collector=(root/'phoenix_selected_sources.py').read_text(encoding='utf-8')
i=next(i for i,c in enumerate(nb['cells']) if ''.join(c.get('source',[])).startswith('# HOY 2'))
source='''# HOY 2 — STREAMING + CIENCIA: muestras en /content; metadatos en Drive
import importlib, importlib.util, importlib.metadata, subprocess, sys
from pathlib import Path
DRIVE_PROJECT=Path('/content/drive/MyDrive/Phoenix-AI')
if not DRIVE_PROJECT.is_dir():
    raise FileNotFoundError('Monta Drive y confirma la carpeta Phoenix-AI.')
if 'pipeline' not in globals():
    raise RuntimeError('Ejecuta INICIO V2 antes de esta celda.')
missing=[name for name in ('datasets','huggingface_hub') if not importlib.util.find_spec(name)]
if missing:
    subprocess.check_call([sys.executable,'-m','pip','install',*missing])
LOCAL_ROOT=Path('/content/Phoenix-AI-working')
LOCAL_ROOT.mkdir(parents=True,exist_ok=True)
LOCAL_CACHE=Path('/content/phoenix_hf_cache')
LOCAL_CACHE.mkdir(parents=True,exist_ok=True)
METADATA_ROOT=DRIVE_PROJECT/'training_metadata/stream_science_v2'
PERSISTENT_ROOT=DRIVE_PROJECT/'training_persistent/stream_science_v2'
V3_READY=False
print('Entrada: streaming. Muestra y caché:',LOCAL_ROOT,LOCAL_CACHE)
print('Drive conserva solo documentación y los checkpoints que produzca PASO 8.')
print('Límite de muestras: 8 MiB/fuente y 64 MiB total serializado, antes de comprimir.')
'''
source+='\nPIPELINE_SELECTED_SOURCE = '+repr(pipeline_source)+'\n'
source+='''Path(pipeline.__file__).write_text(PIPELINE_SELECTED_SOURCE,encoding='utf-8')
pipeline=importlib.reload(pipeline)
'''
source+=collector
source+='''
SELECTED_PACKAGE=collect_selected(LOCAL_ROOT,package='stream_science_v2',
    metadata_root=METADATA_ROOT,cache_dir=LOCAL_CACHE)
print('FUENTES LISTAS. Ejecuta PASO 5C y después PASOS 6–10.')
print('Al terminar una sesión, /content puede borrarse. Conservamos revisiones y hashes para reconstruir y comprobar la misma muestra.')
'''
ast.parse(source)
nb['cells'][i]=dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=source.splitlines(keepends=True))
j=next(i for i,c in enumerate(nb['cells']) if ''.join(c.get('source',[])).startswith('# PASO 5C'))
activation='''# PASO 5C — corpus temporal + checkpoints persistentes
if 'SELECTED_PACKAGE' not in globals() or 'activate_selected' not in globals():
    raise RuntimeError('Ejecuta HOY 2 y espera FUENTES LISTAS.')
V3_READY=False
RUN,corpus_report=activate_selected(SELECTED_PACKAGE,pipeline,persistent_root=PERSISTENT_ROOT)
V3_READY=True
print('Corpus, tokenizador y tokens temporales:',RUN)
print('Checkpoints persistentes:',pipeline.checkpoint_directory(RUN))
print('Documentos por split:',corpus_report['counts'])
print('PASO 8 conserva last.pt para reanudar y best.pt con pesos de inferencia.')
print('Para el piloto de ~39M parámetros: pesos FP32 ~150 MiB; last+best ~600 MiB, más espacio temporal al guardar.')
print('Continúa con PASO 6. Para entrenar en PASO 8 selecciona una GPU de Colab.')
'''
ast.parse(activation)
nb['cells'][j]=dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=activation.splitlines(keepends=True))
header=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('# CONTINUAR AQU'))
header['source']='''# CONTINUAR AQUÍ — STREAMING CON CIENCIA Y ESPACIO CONTROLADO

Ejecuta HOY 2 y PASO 5C. HOY 2 lee los datasets por streaming y guarda solo una muestra
limitada en el disco temporal de Colab. Añade ciencias con ARC-Easy y ARC-Challenge,
además de Aya, GSM8K, programación, traducción y textos CC0. Conserva condiciones
publicadas, versiones y atribución. No descarga datos oficiales de test para entrenar.
Drive conserva documentación y los checkpoints del piloto, no otra copia del corpus.
Si termina el runtime, hay que reconstruir la muestra temporal con el plan guardado;
el entrenamiento solo reanuda si los hashes y la configuración coinciden.
No repitas HOY 1: ese derivado histórico ya se creó y se conserva.
'''.splitlines(keepends=True)
startup=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('# INICIO V2'))
lines=''.join(startup['source']).splitlines(keepends=True)
for k,line in enumerate(lines):
    if line.startswith('MODULE_SOURCES = '):
        payload=ast.literal_eval(line.split('=',1)[1].strip())
        payload['phoenix_pipeline_v2.py']=pipeline_source
        lines[k]='MODULE_SOURCES = '+repr(payload)+'\n'
        break
else:raise RuntimeError('No se encontró la fuente del módulo de inicio')
startup['source']=''.join(lines).splitlines(keepends=True)
startup['execution_count']=None;startup['outputs']=[]
ast.parse(''.join(startup['source']))
if p.read_bytes()!=before:raise RuntimeError('Notebook modificado externamente; guarda y reintenta.')
backup=root/'notebook_backups';backup.mkdir(exist_ok=True)
(backup/('before_stream_science_'+hashlib.sha256(before).hexdigest()[:12]+'.ipynb')).write_bytes(before)
temp=p.with_suffix('.ipynb.tmp');temp.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8');temp.replace(p)
print('HOY 2 actualizado: streaming temporal + ARC. Índice:',i,'| PASO 5C:',j)
