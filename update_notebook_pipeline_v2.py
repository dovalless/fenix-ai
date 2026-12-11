"""Replace only the unexecuted steps 5-9; preserve historical cells and outputs."""
import ast
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
path=root/'Phoenix_AI_Training_01_ipynb_ (2).ipynb'
before=path.read_bytes()
nb=json.loads(before.decode('utf-8'))
marker='PHOENIX PIPELINE V2 — INICIO'
if any(marker in ''.join(c.get('source',[])) for c in nb['cells']):
    raise SystemExit('La secuencia V2 ya está instalada; no se duplicó.')
start=next(i for i,c in enumerate(nb['cells']) if ''.join(c.get('source',[])).startswith('## PASOS 5–9'))
old_steps=nb['cells'][start:]
if any(c.get('execution_count') is not None or c.get('outputs') for c in old_steps if c['cell_type']=='code'):
    raise RuntimeError('Los pasos anteriores tienen resultados nuevos. Revisarlos antes de reemplazar.')

def code(s):
    return dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=s.splitlines(keepends=True))
def md(s):
    return dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True))

cells=[md('''# PHOENIX PIPELINE V2 — INICIO

Ejecuta desde aquí hacia abajo. Esta secuencia reemplaza los PASOS 5–9 anteriores.
Los pasos PREPARACIÓN, CONFIGURACIÓN y PRUEBA DEL MOTOR se pueden ejecutar sin permisos de corpus ni GPU.
El PASO 5 solo prepara un subconjunto explícitamente revisado y no exige aprobar todo el historial.
El PASO 8 requiere GPU y completa únicamente un piloto de ingeniería, no un asistente general terminado.
Los módulos están incluidos en la celda: no hace falta subir los .py manualmente.
Solo se crean artefactos en training/pipeline_v2/general_pilot_v2; las fuentes y V1 se conservan.
Las salidas históricas anteriores no se han borrado.
''')]

payload={name:(root/name).read_text(encoding='utf-8') for name in ('phoenix_pipeline_v2.py','phoenix_model_v2.py')}
setup='''# PREPARACIÓN — dependencias y módulos de esta secuencia
import importlib, importlib.util, importlib.metadata, subprocess, sys
from pathlib import Path
if not importlib.util.find_spec('torch'):
    raise RuntimeError('Este kernel no tiene PyTorch. Selecciona un runtime de Colab con PyTorch; no se instala otra versión de CUDA aquí.')
missing=[name for name in ('numpy','tokenizers') if not importlib.util.find_spec(name)]
if missing:
    subprocess.check_call([sys.executable,'-m','pip','install',*missing])
'''
setup+='\nMODULE_SOURCES = '+repr(payload)+'\n'
setup+='''module_dir=Path('/content/phoenix_pipeline_v2_modules')
module_dir.mkdir(parents=True,exist_ok=True)
for name,source in MODULE_SOURCES.items():
    (module_dir/name).write_text(source,encoding='utf-8')
if str(module_dir) not in sys.path:
    sys.path.insert(0,str(module_dir))
for name in ('phoenix_pipeline_v2','phoenix_model_v2'):
    if name in sys.modules:
        importlib.reload(sys.modules[name])
import phoenix_pipeline_v2 as pipeline
import phoenix_model_v2 as engine
print('Módulos V2 preparados. Versiones:')
for name in ('torch','numpy','tokenizers'):
    print(name,importlib.metadata.version(name))
'''
cells.append(code(setup))
cells.append(code('''# CONFIGURACIÓN — selección explícita; confirma los nombres impresos
from pathlib import Path
BASE=Path('/content/drive/MyDrive/Phoenix-AI')
if not BASE.is_dir():
    raise FileNotFoundError('Monta Drive y confirma la carpeta Phoenix-AI.')
SOURCE=BASE/'data/processed/phoenix_corpus_v2_1_20261114_195452_040587/approved'
RIGHTS=BASE/'data/compliance/run_20261116_150246/source_rights_review.csv'
RUN=pipeline.configure(BASE,SOURCE,RIGHTS,session='general_pilot_v2',
    seq_len=512,batch_size=1,accumulation=8,max_steps=1000,save_every=100)
print('Corpus seleccionado:',SOURCE)
print('Matriz de revisión:',RIGHTS)
print('Fuente y matriz deben existir:',SOURCE.is_dir(),RIGHTS.is_file())
print('Modelo piloto de unos 39M parámetros. No se sustituye la arquitectura final general.')
'''))
cells.append(code('''# PRUEBA DEL MOTOR — CPU, pesos sintéticos pequeños, sin datos de Drive
engine.smoke_test()
'''))
cells.append(code('''# PASO 5 — fuentes seleccionadas, hashes, procedencia, duplicados y splits
corpus_report=pipeline.prepare(RUN)
print('Conteos:',corpus_report['counts'])
print('Idiomas por split:',corpus_report['languages'])
print('Si faltan derechos, corrige la evidencia del subconjunto seleccionado antes de continuar.')
'''))
cells.append(code('''# PASO 6 — BPE con alfabeto completo de bytes, solo entrenamiento
tokenizer_report=pipeline.tokenizer_stage(RUN)
print(tokenizer_report)
'''))
cells.append(code('''# PASO 7 — IDs uint16 little-endian, integridad y estadísticas por idioma
token_report=pipeline.tokenize_stage(RUN)
for split,stats in token_report['splits'].items():
    print(split,stats)
print('Revisa el equilibrio por tokens. Este piloto aún no incorpora instrucciones ni traducción paralela.')
'''))
cells.append(code('''# PASO 8 — entrenamiento GPU recuperable con warmup y descenso de aprendizaje
checkpoint=pipeline.train_stage(RUN)
print('Checkpoint del piloto:',checkpoint)
'''))
cells.append(code('''# PASO 9 — test reservado, cobertura medida y pérdida por idioma en CPU
evaluation=pipeline.evaluate_stage(RUN,max_blocks=512)
'''))
cells.append(code('''# PASO 10 — generación real con caché KV y latencia de primer token en CPU
# El checkpoint es un modelo base: todavía no ha recibido ajuste conversacional.
generation=pipeline.demo_stage(RUN,prompt='Explica qué es una función en Python.',max_new_tokens=64)
'''))
cells.append(md('''## Después del piloto

Para llegar al objetivo general faltan corpus revisados de ciencia, matemáticas, código,
literatura, instrucciones y traducciones paralelas; un presupuesto de entrenamiento decidido
según los tokens medidos; comparación de tamaños; ajuste de instrucciones; cuantización y
exportación; evaluación funcional y humana; y medición en CPU x86 y ARM64 real.
La búsqueda de información actualizada requiere una capa de recuperación y citas adicional.
El piloto no implementa navegación web ni certifica calidad general, ARM o permisos legales.
La deduplicación V2 cubre igualdad normalizada y prefijos compartidos; quedan posibles
duplicados semánticos que requieren un análisis posterior.
'''))

for cell in cells:
    if cell['cell_type']=='code':
        ast.parse(''.join(cell['source']))
for name,source in payload.items():
    compile(source,name,'exec')
nb['cells']=nb['cells'][:start]+cells
encoded=(json.dumps(nb,ensure_ascii=False,indent=1)+'\n').encode('utf-8')
if path.read_bytes()!=before:
    raise RuntimeError('El notebook cambió mientras se editaba. Guarda y vuelve a intentar.')
backup=root/'notebook_backups'
backup.mkdir(exist_ok=True)
backup_path=backup/('before_pipeline_v2_'+hashlib.sha256(before).hexdigest()[:12]+'.ipynb')
if not backup_path.exists():
    backup_path.write_bytes(before)
temp=path.with_suffix('.ipynb.tmp')
temp.write_bytes(encoded)
temp.replace(path)
check=json.loads(path.read_text(encoding='utf-8'))
assert check['cells'][:start]==json.loads(before.decode('utf-8'))['cells'][:start]
print('Notebook actualizado; celdas:',len(check['cells']),'| bloque V2 empieza en índice:',start)
print('Celdas históricas preservadas:',start,'| copia anterior:',backup_path.name)
