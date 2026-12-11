import ast
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
p=root/'Phoenix_AI_Training_01_ipynb_ (2).ipynb'
before=p.read_bytes();nb=json.loads(before.decode('utf-8'))
pipeline_source=(root/'phoenix_pipeline_v2.py').read_text(encoding='utf-8')
collector=(root/'phoenix_selected_sources.py').read_text(encoding='utf-8')

index=next(i for i,c in enumerate(nb['cells']) if ''.join(c.get('source',[])).startswith('# HOY 2'))
new='''# HOY 2 — descargar fuentes seleccionadas automáticamente (sin formulario)
import importlib, importlib.util, importlib.metadata, subprocess, sys
from pathlib import Path
BASE=Path('/content/drive/MyDrive/Phoenix-AI')
if not BASE.is_dir():
    raise FileNotFoundError('Monta Drive y confirma la carpeta Phoenix-AI antes de descargar.')
if 'pipeline' not in globals():
    raise RuntimeError('Ejecuta INICIO V2 antes de esta celda.')
missing=[name for name in ('datasets','huggingface_hub') if not importlib.util.find_spec(name)]
if missing:
    subprocess.check_call([sys.executable,'-m','pip','install',*missing])
V3_READY=False
'''
new+='\nPIPELINE_SELECTED_SOURCE = '+repr(pipeline_source)+'\n'
new+='''Path(pipeline.__file__).write_text(PIPELINE_SELECTED_SOURCE,encoding='utf-8')
pipeline=importlib.reload(pipeline)
'''
new+=collector
new+='\nSELECTED_PACKAGE=collect_selected(BASE,package="selected_sources_v1")\n'
new+='print("FUENTES LISTAS. Ahora ejecuta PASO 5C, justo debajo.")\n'
ast.parse(new)
nb['cells'][index]=dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=new.splitlines(keepends=True))
activate=next(i for i,c in enumerate(nb['cells']) if ''.join(c.get('source',[])).startswith('# PASO 5C'))
source='''# PASO 5C — preparar fuentes seleccionadas y continuar con PASOS 6–10
if 'SELECTED_PACKAGE' not in globals() or 'activate_selected' not in globals():
    raise RuntimeError('Ejecuta HOY 2 y espera FUENTES LISTAS antes de esta celda.')
V3_READY=False
RUN,corpus_report=activate_selected(SELECTED_PACKAGE,pipeline)
V3_READY=True
print('Corpus seleccionado preparado:',RUN)
print('Documentos por split:',corpus_report['counts'])
print('Selección por condiciones publicadas; no certificación legal automática ni revisión humana inventada.')
print('Continúa con PASO 6. PASO 8 requiere un runtime GPU.')
'''
ast.parse(source)
nb['cells'][activate]=dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=source.splitlines(keepends=True))
header=next(i for i,c in enumerate(nb['cells']) if ''.join(c.get('source',[])).startswith('# CONTINUAR AQU'))
nb['cells'][header]['source']='''# CONTINUAR AQUÍ — FUENTES SELECCIONADAS SIN FORMULARIO

HOY 1 ya preparó el derivado histórico; no necesitas repetirlo para la nueva descarga.
Ejecuta HOY 2: obtiene muestras limitadas de Aya, GSM8K, OpenCodeGeneticInstruct,
MBPP, traducciones SMOL y registros CC0 de Common Corpus.
Se guardan condiciones publicadas, versión exacta, atribución y hashes. Si una fuente
cambia de condiciones o no puede verificarse, se omite y queda registrada la causa.
No tienes que elegir ni marcar licencias. El formulario anterior fue retirado.
Después ejecuta PASO 5C y PASOS 6–10, consecutivos debajo. Esta selección conserva los
datasets antiguos sin mezclarlos con fuentes que siguen pendientes de documentación.
Los splits oficiales de evaluación no se incorporan a la descarga de entrenamiento.
'''.splitlines(keepends=True)
# Refresh embedded pipeline for future Colab sessions as well.
start=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('# INICIO V2'))
lines=''.join(start['source']).splitlines(keepends=True)
for i,line in enumerate(lines):
    if line.startswith('MODULE_SOURCES = '):
        sources=ast.literal_eval(line.split('=',1)[1].strip())
        sources['phoenix_pipeline_v2.py']=pipeline_source
        lines[i]='MODULE_SOURCES = '+repr(sources)+'\n'
        break
else:raise RuntimeError('No se encontró el paquete de módulos de inicio')
start['source']=''.join(lines).splitlines(keepends=True)
# Startup has changed, so clear only its stale execution state; preserve all other saved outputs.
start['outputs']=[];start['execution_count']=None
for cell in (nb['cells'][index],nb['cells'][activate],start):ast.parse(''.join(cell['source']))
if p.read_bytes()!=before:raise RuntimeError('El notebook cambió durante la edición; vuelve a guardar.')
backup=root/'notebook_backups';backup.mkdir(exist_ok=True)
(backup/('before_selected_sources_'+hashlib.sha256(before).hexdigest()[:12]+'.ipynb')).write_bytes(before)
tmp=p.with_suffix('.ipynb.tmp');tmp.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8');tmp.replace(p)
print('Formulario HOY 2 reemplazado por descarga seleccionada. Índice:',index)
print('PASO 5C enlaza el paquete nuevo con el entrenamiento. Índice:',activate)
print('Celdas:',len(nb['cells']),'| historial anterior al bloque V2 conservado')
