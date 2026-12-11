"""Repair provenance in a new derivative and group source/license evidence.

Does not assert copyright clearance or change any prior review decisions.
"""
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen


REGISTRY = {
    'HuggingFaceFW/fineweb': dict(license='ODC-By-1.0', conditions='Dataset attribution; inspect Common Crawl terms and original-content rights.'),
    'HuggingFaceFW/fineweb-2': dict(license='ODC-By-1.0', conditions='Dataset attribution; inspect Common Crawl terms and original-content rights.'),
    'HuggingFaceFW/fineweb-edu': dict(license='ODC-By-1.0', conditions='Dataset attribution; inspect source data and Common Crawl terms.'),
    'HuggingFaceFW/finewiki': dict(license='CC-BY-SA-4.0', conditions='Preserve Wikipedia article attribution and applicable share-alike obligations.'),
    'PleIAs/common_corpus': dict(license='PER_RECORD', conditions='Inspect document license, identifier, attribution and public-domain basis.'),
    'HuggingFaceTB/finemath': dict(license='ODC-By-1.0', conditions='Dataset attribution; inspect original-content rights and publisher terms.'),
    'open-web-math/open-web-math': dict(license='ODC-By-1.0', conditions='Dataset attribution; inspect Common Crawl terms and original-content rights.'),
}


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


def canonical_source(row):
    """Paths establish a candidate mapping; retain the old label and the evidence basis."""
    path=str(row.get('source_file','')).replace('\\','/').lower()
    rules=[
        (('fineweb_edu','fineweb-edu'), 'HuggingFaceFW/fineweb-edu'),
        (('common_corpus',), 'PleIAs/common_corpus'),
        (('finewiki',), 'HuggingFaceFW/finewiki'),
        (('finemath',), 'HuggingFaceTB/finemath'),
        (('openwebmath','open_web_math'), 'open-web-math/open-web-math'),
        (('phoenix_en_clean001','fineweb_en_part'), 'HuggingFaceFW/fineweb'),
        (('phoenix_es_clean001','fineweb2_es_part','multilingual_v2/'), 'HuggingFaceFW/fineweb-2'),
    ]
    for needles,repo in rules:
        if any(needle in path for needle in needles): return repo,'collector_source_file_path'
    declared=str(row.get('source','')).strip()
    aliases={'FineWeb-2':'HuggingFaceFW/fineweb-2','FineWiki':'HuggingFaceFW/finewiki',
             'Common Corpus':'PleIAs/common_corpus','FineMath':'HuggingFaceTB/finemath',
             'OpenWebMath':'open-web-math/open-web-math','FineWeb-Edu':'HuggingFaceFW/fineweb-edu'}
    if declared in REGISTRY: return declared,'declared_repository'
    if declared in aliases: return aliases[declared],'declared_source_alias'
    return 'UNRESOLVED','missing_or_ambiguous_source'


def normalized_license(value):
    value=str(value or 'unknown').strip()
    aliases={'cc0':'CC0-1.0','cc-by':'CC-BY-unspecified','cc-by-sa':'CC-BY-SA-unspecified',
             'public domain':'PUBLIC-DOMAIN-DECLARED','unknown':'UNKNOWN',
             'dataset-level license':'DATASET-LEVEL-UNSPECIFIED'}
    return aliases.get(value.lower(),value)


def fetch_card(repo,out):
    """Save a small current publisher card at a pinned revision; no corpus download."""
    def get(url,limit):
        req=Request(url,headers={'User-Agent':'PhoenixAI-evidence-review/3'})
        with urlopen(req,timeout=20) as f:
            data=f.read(limit+1)
        if len(data)>limit: raise ValueError('Evidence response exceeds size limit')
        return data
    metadata=get('https://huggingface.co/api/datasets/'+repo,4*1024*1024)
    info=json.loads(metadata)
    revision=info.get('sha','')
    if not re.fullmatch('[0-9a-fA-F]{40,64}',revision):
        raise ValueError('Publisher API did not provide an immutable revision')
    url='https://huggingface.co/datasets/'+repo+'/resolve/'+revision+'/README.md'
    card=get(url,4*1024*1024)
    stem=repo.replace('/','__')
    (out/(stem+'.api.json')).write_bytes(metadata)
    target=out/(stem+'.README.md'); target.write_bytes(card)
    return dict(status='fetched',repository=repo,observed_revision=revision,
                publisher_card_url=url,card_sha256=sha256(target),
                dataset_revision_at_original_download='NOT_RECORDED',
                publisher_metadata_license=(info.get('cardData') or {}).get('license'))


def build_derivative(run,fetch_documents=True):
    run=Path(run)
    cfg=json.loads((run/'config.json').read_text(encoding='utf-8'))
    base=Path(cfg['base']).resolve(); source=Path(cfg['source_dir'])
    files=sorted(p for p in source.glob('approved_*.jsonl.gz') if 'unknown' not in p.name)
    if not files: raise FileNotFoundError('No se encontraron archivos del lote seleccionado')
    output=run/'source_derivative_v3'
    if output.exists():
        report=json.loads((output/'manifest.json').read_text(encoding='utf-8'))
        for rel,expected in report['input_hashes'].items():
            if sha256(base/rel)!=expected: raise RuntimeError('Cambió una entrada; usa otra sesión')
        for rel,expected in report['output_hashes'].items():
            if sha256(output/rel)!=expected: raise RuntimeError('Derivado alterado; conserva para inspección')
        print('Derivado existente verificado:',output)
        print('Documentos:',report['documents'],'| grupos:',len(report['groups']))
        return report
    partial=run/'source_derivative_v3.partial'
    partial.mkdir(exist_ok=False)
    group_dir=partial/'groups'; group_dir.mkdir()
    handles={}; groups={}; sources=Counter(); n=missing_url=label_changes=0
    inputs={p.relative_to(base).as_posix():sha256(p) for p in files}
    print('Preparando derivado independiente; archivos de entrada:',len(files),flush=True)
    try:
        for path in files:
            with gzip.open(path,'rt',encoding='utf-8') as f:
                for line_no,line in enumerate(f,1):
                    if not line.strip(): continue
                    row=json.loads(line)
                    if not isinstance(row,dict): raise ValueError('Registro inválido en '+str(path))
                    repo,basis=canonical_source(row)
                    license_value=normalized_license(row.get('license',row.get('license_id')))
                    lang=str(row.get('language','unknown'))
                    key=(repo,license_value,lang)
                    group_id=hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
                    if group_id not in handles:
                        filename='group_'+group_id+'.jsonl.gz'
                        handles[group_id]=gzip.open(group_dir/filename,'wt',encoding='utf-8')
                        groups[group_id]=dict(source=repo,declared_record_license=license_value,language=lang,
                            file='groups/'+filename,documents=0,missing_url=0,
                            source_file=path.relative_to(base).as_posix())
                    original_source=row.get('source')
                    corrected=dict(row)  # original source preserved explicitly below
                    if repo != 'UNRESOLVED':
                        corrected['source']=repo
                    corrected['phoenix_provenance_v3']=dict(canonical_source_candidate=repo,
                        mapping_basis=basis,original_declared_source=original_source,
                        original_declared_license=row.get('license'),
                        parent_file=path.relative_to(base).as_posix(),parent_line=line_no,
                        parent_sha256=inputs[path.relative_to(base).as_posix()],
                        publisher_dataset_license=REGISTRY.get(repo,{}).get('license','UNKNOWN'),
                        rights_status='DOCUMENTARY_REVIEW_PENDING')
                    handles[group_id].write(json.dumps(corrected,ensure_ascii=False)+'\n')
                    n+=1; sources[repo]+=1; groups[group_id]['documents']+=1
                    if not (row.get('url') or row.get('source_url')):
                        missing_url+=1;groups[group_id]['missing_url']+=1
                    if original_source!=repo: label_changes+=1
            print('Procesado:',path.name,'| total:',n,flush=True)
    finally:
        for f in handles.values(): f.close()
    cards=partial/'publisher_documents';cards.mkdir()
    evidence={}
    for repo in sorted(sources):
        if repo not in REGISTRY: continue
        print('Ficha oficial:',repo,flush=True)
        if fetch_documents:
            try: evidence[repo]=fetch_card(repo,cards)
            except Exception as exc:
                evidence[repo]=dict(status='unavailable',error=type(exc).__name__,
                    publisher_card_url='https://huggingface.co/datasets/'+repo)
        else: evidence[repo]=dict(status='not_requested')
    fields=['group_id','file_path','documents','source','declared_record_license',
            'publisher_dataset_license','publisher_card_url','document_status','sha256',
            'observed_license','training_allowed','decision','reviewer','review_date_utc','evidence_url','notes']
    with (partial/'group_rights_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for gid,item in sorted(groups.items()):
            doc=evidence.get(item['source'],{})
            writer.writerow(dict(group_id=gid,file_path=item['file'],documents=item['documents'],
                source=item['source'],declared_record_license=item['declared_record_license'],
                publisher_dataset_license=REGISTRY.get(item['source'],{}).get('license','UNKNOWN'),
                publisher_card_url=doc.get('publisher_card_url',''),document_status=doc.get('status','missing'),
                sha256=sha256(partial/item['file']),training_allowed='NO',decision='PENDING',
                observed_license='',reviewer='',review_date_utc='',evidence_url='',
                notes='Candidate mapping; source-level license does not certify all records.'))
    report=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),documents=n,sources=dict(sources),
        grouped_records=sum(g['documents'] for g in groups.values()),groups=groups,
        records_without_url=missing_url,canonical_label_changes=label_changes,input_hashes=inputs,
        publisher_evidence=evidence,training_approved=False,
        notes=['Original corpus and previous review matrix were not changed.',
               'Candidate source mapping is inferred from collector paths or declared sources.',
               'Current publisher revisions are saved; original downloaded revisions remain unknown.',
               'Record-level license declarations are preserved; no automatic legal certification.'])
    if n!=report['grouped_records']: raise AssertionError('No coincide el conteo agrupado')
    report['initial_review_sha256']=sha256(partial/'group_rights_review.csv')
    # The review CSV is deliberately editable. Data shards and publisher evidence are immutable.
    report['output_hashes']={p.relative_to(partial).as_posix():sha256(p)
                            for p in partial.rglob('*') if p.is_file()
                            and p.name!='group_rights_review.csv'}
    (partial/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    partial.replace(output)
    print('\nDERIVADO V3 COMPLETADO:',output)
    print('Documentos:',n,'| grupos fuente/licencia/idioma:',len(groups))
    print('Fuentes:',dict(sources))
    print('Sin URL conservada:',missing_url)
    print('Fichas descargadas:',sum(e.get('status')=='fetched' for e in evidence.values()),'/',len(evidence))
    print('Revisión agrupada:',output/'group_rights_review.csv')
    print('Guarda el notebook con Ctrl+S para leer estos resultados antes de entrenar.')
    return report


def activate_reviewed_groups(run, pipeline):
    """Connect only reviewed groups to steps 5-10; no requirement to approve others."""
    import shutil
    run=Path(run)
    cfg=json.loads((run/'config.json').read_text(encoding='utf-8'))
    root=run/'source_derivative_v3'
    review_path=root/'group_rights_review.csv'
    with review_path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    approved=[]
    for row in rows:
        if row.get('training_allowed','').strip().lower() not in ('yes','si','sí'):
            continue
        if row.get('decision','').strip().lower()!='approved':
            continue
        missing=[k for k in ('reviewer','review_date_utc','evidence_url','observed_license')
                 if not row.get(k,'').strip()]
        if missing: raise RuntimeError('Grupo '+row['group_id']+' sin evidencia: '+', '.join(missing))
        if row.get('source')=='UNRESOLVED':
            raise RuntimeError('La fuente del grupo no se ha identificado: '+row['group_id'])
        src=(root/row['file_path']).resolve()
        if not src.is_relative_to(root.resolve()): raise ValueError('Ruta de grupo inválida')
        if sha256(src)!=row['sha256']: raise RuntimeError('El grupo cambió después de su revisión')
        approved.append(row)
    if not approved:
        print('NO HAY GRUPOS CON REVISIÓN COMPLETADA. El derivado ya está preparado y las fichas están guardadas.')
        print('Revisa:',review_path)
        print('Completa solo los grupos elegidos: observed_license, training_allowed=yes, decision=approved,')
        print('reviewer, review_date_utc y evidence_url. No se requiere aprobar el resto del historial.')
        print('No se cambió RUN ni se inició entrenamiento.')
        return None
    selection_hash=hashlib.sha256(json.dumps(approved,sort_keys=True).encode()).hexdigest()[:12]
    target=run/('reviewed_selection_'+selection_hash)
    selection=target/'approved'
    if not target.exists():
        partial=target.with_name(target.name+'.partial')
        partial.mkdir(exist_ok=False);(partial/'approved').mkdir()
        fields=['file_path','sha256','training_allowed','decision','reviewer','evidence_url',
                'observed_license','review_date_utc']
        with (partial/'selected_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for row in approved:
                filename='approved_'+row['group_id']+'.jsonl.gz'
                shutil.copyfile(root/row['file_path'],partial/'approved'/filename)
                relative=(target/'approved'/filename).relative_to(Path(cfg['base'])).as_posix()
                record={k:row.get(k,'') for k in fields}
                record['file_path']=relative
                writer.writerow(record)
        partial.replace(target)
    session='reviewed_v3_'+selection_hash
    options={key:cfg[key] for key in ('seed','vocab_size','seq_len','batch_size','accumulation',
        'max_steps','save_every','eval_blocks','learning_rate','warmup_steps','min_lr_ratio',
        'd_model','n_layers','n_heads','n_kv_heads','intermediate_size')}
    new_run=pipeline.configure(cfg['base'],selection,target/'selected_review.csv',session=session,**options)
    report=pipeline.prepare(new_run)
    print('Selección revisada activa:',len(approved),'grupos. Ahora puedes continuar con PASO 6.')
    return new_run,report
