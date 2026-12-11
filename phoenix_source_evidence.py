"""Collect source metadata for the selected files; never approves rights."""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


def collect_source_evidence(run):
    run=Path(run)
    cfg=json.loads((run/'config.json').read_text(encoding='utf-8'))
    base=Path(cfg['base']).resolve()
    source=Path(cfg['source_dir'])
    result=[]
    for path in sorted(source.glob('approved_*.jsonl.gz')):
        if 'unknown' in path.name:
            continue
        sources,licenses,inputs=Counter(),Counter(),Counter()
        total=missing_url=0
        with gzip.open(path,'rt',encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                row=json.loads(line)
                if not isinstance(row,dict):
                    raise ValueError('Registro no es un objeto JSON')
                total+=1
                sources[str(row.get('source','MISSING'))]+=1
                licenses[str(row.get('license',row.get('license_id','MISSING')))]+=1
                inputs[str(row.get('source_file','MISSING'))]+=1
                if not (row.get('url') or row.get('source_url')):
                    missing_url+=1
        evidence=[]
        for relative,count in inputs.items():
            if relative=='MISSING':
                continue
            original=(base/relative).resolve()
            if not original.is_relative_to(base) or not original.is_file():
                evidence.append(dict(source_file=relative,records=count,original_file_found=False))
                continue
            metadata={}
            try:
                with gzip.open(original,'rt',encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            row=json.loads(line)
                            if isinstance(row,dict):
                                # Do not print corpus text or arbitrary credential fields.
                                for key in ('source','config','language','license','license_id'):
                                    value=row.get(key)
                                    if isinstance(value,str): metadata[key]=value[:500]
                            break
            except (OSError,ValueError,EOFError) as exc:
                metadata={'read_error':type(exc).__name__}
            evidence.append(dict(source_file=relative,records=count,original_file_found=True,
                                 first_record_metadata=metadata))
        item=dict(file=path.relative_to(base).as_posix(),documents=total,
            declared_sources=dict(sources),declared_licenses=dict(licenses),
            source_file_counts=dict(inputs),records_without_url=missing_url,
            original_metadata_samples=evidence)
        result.append(item)
        print('\nARCHIVO:',path.name,'| documentos:',total)
        print('Fuentes declaradas:',dict(sources))
        print('Licencias declaradas (sin verificar):',dict(licenses))
        print('Registros sin URL:',missing_url)
        for sample in evidence[:12]:
            print('  Original:',sample['source_file'],'|',sample.get('first_record_metadata',{}))
        print('  Archivos de entrada:',len(evidence),'(todos incluidos en el reporte)')
    if not result:
        raise FileNotFoundError('No se encontraron archivos seleccionados')
    report=dict(selected_files=len(result),files=result,automatic_approval=False,
        limitations=['Las etiquetas source/license pueden haber sido asignadas por limpiadores.',
                    'Muestras de metadatos originales no prueban todos los derechos de un archivo.',
                    'No se ha modificado ninguna decisión de revisión.'])
    target=run/'source_evidence.json'
    temp=target.with_suffix('.json.tmp')
    temp.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(target)
    print('\nReporte guardado:',target)
    print('FIN DE EVIDENCIA. Guarda el notebook con Ctrl+S para revisar estas salidas.')
    return report
