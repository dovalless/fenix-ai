"""Explain missing review fields without changing review decisions or corpus."""
import csv
import json
from pathlib import Path


def inspect_rights(run):
    run = Path(run)
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    source = Path(config['source_dir'])
    matrix = Path(config['rights_csv'])
    with matrix.open(encoding='utf-8-sig', newline='') as f:
        review = {r['file_path'].replace('\\', '/'): r for r in csv.DictReader(f)}
    files = sorted(p for p in source.glob('approved_*.jsonl.gz') if 'unknown' not in p.name)
    if not files:
        raise FileNotFoundError('No se encontraron archivos en la carpeta de corpus seleccionada.')
    rows = []
    for path in files:
        relative = path.relative_to(Path(config['base'])).as_posix()
        evidence = review.get(relative, {})
        missing = []
        if not evidence:
            missing.append('fila en la matriz')
        if evidence.get('training_allowed', '').strip().lower() not in ('yes', 'si', 'sí'):
            missing.append('training_allowed')
        if evidence.get('decision', '').strip().lower() != 'approved':
            missing.append('decision')
        missing.extend(k for k in ('reviewer', 'evidence_url', 'observed_license',
                                   'review_date_utc', 'sha256') if not evidence.get(k, '').strip())
        rows.append(dict(file_path=relative, missing_fields=missing,
                         decision=evidence.get('decision', 'MISSING')))
    report = dict(matrix=str(matrix), selected_files=len(rows),
                  pending_files=sum(bool(r['missing_fields']) for r in rows), files=rows)
    target = run / 'rights_diagnostic.json'
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(target)
    print('ESTADO:', 'REVISIÓN PENDIENTE' if report['pending_files'] else 'CAMPOS COMPLETOS; COMPROBANDO HASHES')
    print('Matriz existente:', matrix)
    print('Archivos seleccionados:', len(rows), '| pendientes:', report['pending_files'])
    for row in rows:
        if row['missing_fields']:
            print('  ', Path(row['file_path']).name, '| faltan:', ', '.join(row['missing_fields']))
    print('Informe:', target)
    if report['pending_files']:
        print('No se creó corpus de entrenamiento. No ejecutes PASOS 6–10 todavía.')
        print('Las decisiones son campos de revisión manual creados por este proyecto; no son un rechazo de Hugging Face ni un fallo del motor.')
        print('No marques APPROVED sin revisar y documentar las fuentes realmente incluidas en cada archivo.')
    return report
