"""Bounded, pinned publisher datasets selected by documented license policy."""
import ast
import gzip
import hashlib
import itertools
import io
import json
import os
import re
import sys
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

POLICY_VERSION='publisher-selection-v1'
MAX_BYTES_PER_SOURCE=8*1024*1024
MAX_BYTES_TOTAL=64*1024*1024
LANGUAGES={'eng':'en','spa':'es','por':'pt','fra':'fr','deu':'de','ita':'it','jpn':'ja','zho':'zh'}
SOURCES=[
 dict(repo='allenai/ai2_arc',config=None,license='cc-by-sa-4.0',kind='science',maximum=3400,scan=4000),
 dict(repo='CohereLabs/aya_dataset',config='default',license='apache-2.0',kind='aya',maximum=16000,scan=202400),
 dict(repo='openai/gsm8k',config='main',license='mit',kind='math',maximum=7473,scan=7473),
 dict(repo='nvidia/OpenCodeGeneticInstruct',config='qwen2.5-32b-instruct',license='cc-by-4.0',kind='code',maximum=5000,scan=8000),
 dict(repo='google-research-datasets/mbpp',config='full',license='cc-by-4.0',kind='mbpp',maximum=374,scan=374),
 dict(repo='google/smol',config=None,license='cc-by-4.0',kind='translation',maximum=2100,scan=3000),
 dict(repo='PleIAs/common_corpus',config='default',license='per-record-cc0',kind='cc0',maximum=2000,scan=20000),
]


def gzip_writer(path):
    return io.TextIOWrapper(gzip.GzipFile(filename=str(path),mode='wb',mtime=0),encoding='utf-8')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def save(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)


def transform(row,spec):
    kind=spec['kind'];language='en';messages=None
    if kind=='science':
        choices=row.get('choices') or {}
        labels,texts=choices.get('label',[]),choices.get('text',[])
        answer_key=str(row.get('answerKey',''))
        mapping={str(k):v for k,v in zip(labels,texts)}
        if answer_key not in mapping or not isinstance(row.get('question'),str):return None
        question=row['question']+'\n'+'\n'.join(f'{k}. {v}' for k,v in zip(labels,texts))
        answer=answer_key+': '+str(mapping[answer_key])
    elif kind=='aya':
        language=LANGUAGES.get(row.get('language_code'))
        if not language:return None
        question,answer=row.get('inputs'),row.get('targets')
    elif kind=='math':question,answer=row.get('question'),row.get('answer')
    elif kind=='code':
        question,answer=row.get('input'),row.get('output') or row.get('solution')
        solution=row.get('solution')
        if isinstance(solution,str) and solution.strip():
            try:ast.parse(solution)
            except SyntaxError:return None
    elif kind=='mbpp':
        question,answer=row.get('text'),row.get('code')
        if isinstance(answer,str):
            try:ast.parse(answer)
            except SyntaxError:return None
    elif kind=='translation':
        question,answer=row.get('src'),row.get('trg')
        if not row.get('sl') or not row.get('tl'):return None
        language=str(row['tl'])
        question=f'Translate from {row["sl"]} to {row["tl"]}:\n{question}' if isinstance(question,str) else None
    elif kind=='cc0':
        declared=str(row.get('license','')).strip().lower()
        if declared not in ('cc0','cc0-1.0','cc0 1.0','cc0 1.0 universal'):return None
        text=row.get('text')
        language=str(row.get('language','unknown'))
        language=LANGUAGES.get(language,language)
        if language not in LANGUAGES.values():return None
        if not row.get('identifier'):return None
        if not isinstance(text,str) or not 200<=len(text)<=30000:return None
        return dict(text=text,language=language,task='general_text_cc0')
    else:raise ValueError('Unknown transform')
    if not all(isinstance(s,str) and s.strip() for s in (question,answer)):return None
    if len(question)+len(answer)>20000:return None
    # Explicit task formatting; message metadata retained for future assistant-only SFT.
    messages=[dict(role='user',content=question),dict(role='assistant',content=answer)]
    return dict(text='User: '+question+'\nAssistant: '+answer,language=language,
                messages=messages,task=kind)


def evidence_for(spec,root,api,download,cache_dir=None,pinned_revision=None):
    info=api.dataset_info(spec['repo'],**({'revision':pinned_revision} if pinned_revision else {}))
    if info.gated:raise RuntimeError('Dataset gated; excluded from unattended collection')
    revision=info.sha
    if not revision or not re.fullmatch('[a-fA-F0-9]{40,64}',revision):raise RuntimeError('Missing pinned revision')
    directory=root/spec['repo'].replace('/','__');directory.mkdir()
    cache_args={'cache_dir':str(cache_dir)} if cache_dir else {}
    card=Path(download(repo_id=spec['repo'],repo_type='dataset',revision=revision,filename='README.md',token=False,**cache_args))
    card_text=card.read_text(encoding='utf-8')
    data=info.card_data.to_dict() if info.card_data is not None else {}
    license_value=data.get('license',[])
    values=license_value if isinstance(license_value,list) else [license_value]
    if spec['kind']=='cc0':
        if 'Common Corpus' not in card_text or 'license' not in card_text.lower():
            raise RuntimeError('Common Corpus provenance card changed; excluded')
    elif spec['license'] not in [str(v).lower() for v in values]:
        raise RuntimeError('Publisher license changed or not confirmed: '+repr(values))
    import shutil
    shutil.copyfile(card,directory/'README.md')
    saved_files=['README.md']
    for item in info.siblings or []:
        name=item.rfilename
        if '/' not in name and re.fullmatch(r'(LICENSE|NOTICE|COPYING)(\.[A-Za-z0-9_-]+)?',name,re.I):
            local=Path(download(repo_id=spec['repo'],repo_type='dataset',revision=revision,filename=name,token=False,**cache_args))
            if local.stat().st_size>2*1024*1024:raise RuntimeError('Unexpected large license file')
            shutil.copyfile(local,directory/name);saved_files.append(name)
    metadata=dict(repository=spec['repo'],revision=revision,license=spec['license'],
        evidence_url=f'https://huggingface.co/datasets/{spec["repo"]}/blob/{revision}/README.md',
        files={name:sha(directory/name) for name in saved_files},card_metadata=data,
        review_method='automated-publisher-license-and-row-filter',legal_certification=False)
    save(directory/'evidence.json',metadata)
    return metadata,directory


def collect_selected(base,package='selected_sources_v1',metadata_root=None,cache_dir=None):
    from datasets import load_dataset
    from huggingface_hub import HfApi,hf_hub_download
    base=Path(base)
    if not base.is_dir():raise FileNotFoundError('Mount Drive first')
    metadata_root=Path(metadata_root) if metadata_root else None
    plan_path=None
    if metadata_root:
        metadata_root.mkdir(parents=True,exist_ok=True)
        plan_path=metadata_root/'reconstruction_plan.json'
    settings=dict(policy=POLICY_VERSION,sources=SOURCES,max_bytes_per_source=MAX_BYTES_PER_SOURCE,max_bytes_total=MAX_BYTES_TOTAL)
    if plan_path and plan_path.exists():
        plan=json.loads(plan_path.read_text(encoding='utf-8'))
        if plan['settings']!=settings:raise RuntimeError('La configuración cambió. Usa otro paquete/metadatos.')
    else:
        plan=dict(settings=settings,created_at_utc=datetime.now(timezone.utc).isoformat(),revisions={})
        if plan_path:save(plan_path,plan)
    target=base/'data/curated'/package
    if target.exists():
        result=json.loads((target/'publisher_policy.json').read_text(encoding='utf-8'))
        for name,expected in result['hashes'].items():
            if sha(target/name)!=expected:raise RuntimeError('Saved package hash mismatch: '+name)
        print('Paquete existente verificado:',target)
        print('Conteos:',result['counts'])
        return target
    tmp=target.with_name(target.name+'.partial')
    tmp.mkdir(parents=True,exist_ok=False)
    approved=tmp/'approved';approved.mkdir()
    docs=tmp/'publisher_documents';docs.mkdir()
    counts={};failures={};entries=[];seen=set();notice=[]
    api=HfApi(token=False);total_bytes=0
    for spec in SOURCES:
        repo=spec['repo'];print('\nFUENTE:',repo,'| máximo:',spec['maximum'],flush=True)
        dest=approved/('approved_'+repo.replace('/','__')+'.jsonl.gz')
        partial=dest.with_suffix('.gz.partial')
        n=0;scanned=0;langs=Counter();source_seen=set();source_bytes=0;budget_hit=False
        try:
            proof,directory=evidence_for(spec,docs,api,hf_hub_download,cache_dir=cache_dir,
                                         pinned_revision=plan['revisions'].get(repo))
            revision=proof['revision']
            plan['revisions'][repo]=revision
            if plan_path:save(plan_path,plan)
            configs=[spec['config']]
            if spec['kind']=='science':configs=['ARC-Easy','ARC-Challenge']
            if spec['kind']=='translation':
                available={x.get('config_name') for x in proof['card_metadata'].get('configs',[]) if isinstance(x,dict)}
                wanted=['smolsent__en_es','smolsent__en_fr','smolsent__en_ja','smolsent__en_pt',
                        'smolsent__en_zh','smolsent__en_qu','smolsent__en_ay']
                configs=[x for x in wanted if x in available]
                if not configs:raise RuntimeError('No requested translation train configurations found')
            with gzip_writer(partial) as f:
                for config in configs:
                    stream=load_dataset(repo,name=config,split='train',streaming=True,
                                        revision=revision,token=False,
                                        **({'cache_dir':str(cache_dir)} if cache_dir else {}))
                    per_config=0
                    for index,row in enumerate(itertools.islice(stream,spec['scan'])):
                        scanned+=1
                        item=transform(row,spec)
                        if item is None:continue
                        language=item['language']
                        if spec['kind']=='aya' and langs[language]>=2000:continue
                        if spec['kind']=='cc0' and langs[language]>=250:continue
                        fingerprint=hashlib.sha256(' '.join(item['text'].split()).encode()).hexdigest()
                        if fingerprint in seen or fingerprint in source_seen:continue
                        source_seen.add(fingerprint)
                        identifier=str(row.get('id',row.get('task_id',row.get('identifier',index))))
                        prompt_key=(row.get('src') if spec['kind']=='translation' else
                                    (item.get('messages') or [{}])[0].get('content'))
                        group_key=str(prompt_key or row.get('identifier') or identifier)
                        split_group=hashlib.sha256(' '.join(group_key.casefold().split()).encode()).hexdigest()
                        item.update(source=repo,license='cc0-1.0' if spec['kind']=='cc0' else spec['license'],
                            source_url=f'https://huggingface.co/datasets/{repo}/tree/{revision}',
                            publisher_record_id=identifier,
                            provenance=dict(repository=repo,revision=revision,config=config,original_split='train',
                                collection_policy=POLICY_VERSION,split_group=split_group,
                                original_row_index=index,original_row_id=identifier,
                                upstream_url=row.get('url') or row.get('source_url') or row.get('identifier'),
                                document_evidence_url=proof['evidence_url'],
                                original_row_sha256=hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest(),
                                changes='task formatting; contributor demographic identifiers not retained'),
                            content_sha256=fingerprint)
                        # Keep useful rights/quality metadata and functional tests; never execute downloaded code.
                        for key in ('identifier','collection','creator','title','date','annotation_type',
                                    'test_list','test_setup_code','challenge_test_list','solution','model'):
                            if key in row:item[key]=row[key]
                        serialized=json.dumps(item,ensure_ascii=False)+'\n'
                        serialized_bytes=len(serialized.encode('utf-8'))
                        if source_bytes+serialized_bytes>MAX_BYTES_PER_SOURCE or total_bytes+serialized_bytes>MAX_BYTES_TOTAL:
                            budget_hit=True
                            break
                        f.write(serialized)
                        source_bytes+=serialized_bytes;total_bytes+=serialized_bytes
                        n+=1;per_config+=1;langs[language]+=1
                        if n%1000==0:print('  guardados:',n,flush=True)
                        if n>=spec['maximum'] or (spec['kind']=='translation' and per_config>=300):break
                    if n>=spec['maximum'] or budget_hit:break
            if n==0:raise RuntimeError('No rows met the selected policy')
            partial.replace(dest)
            entry=dict(file_path=dest.relative_to(tmp).as_posix(),sha256=sha(dest),
                repository=repo,license='cc0-1.0' if spec['kind']=='cc0' else spec['license'],
                evidence_file=(directory/'evidence.json').relative_to(tmp).as_posix(),
                evidence_url=proof['evidence_url'],revision=revision,records=n)
            entries.append(entry);counts[repo]=dict(documents=n,scanned=scanned,languages=dict(langs),
                serialized_bytes=source_bytes,byte_budget_reached=budget_hit)
            seen.update(source_seen)
            notice.append(dict(repository=repo,license=entry['license'],revision=revision,
                               evidence=proof['evidence_url']))
            print('  COMPLETADO:',n,'| idiomas:',dict(langs),flush=True)
        except Exception as exc:
            # Keep partial artifact for diagnosis; never include it as successful input.
            failures[repo]=dict(error_type=type(exc).__name__,message=str(exc)[:500],saved_partial_rows=n)
            print('  OMITIDA:',type(exc).__name__,str(exc)[:250],flush=True)
    if not entries:raise RuntimeError('No source completed. Inspect the .partial directory; no training package published.')
    save(tmp/'ATTRIBUTION.json',notice)
    report=dict(type=POLICY_VERSION,created_at_utc=plan['created_at_utc'],
        selected_files=entries,counts=counts,failures=failures,
        policy='Only pinned train splits from the fixed publisher registry, current license matches, CC0 row filter for Common Corpus.',
        legal_certification=False,reviewer='Phoenix automated documentary selection',
        storage=dict(streaming=True,package_location=str(target),serialized_sample_bytes=total_bytes,
            max_bytes_per_source=MAX_BYTES_PER_SOURCE,max_bytes_total=MAX_BYTES_TOTAL,
            cache_dir=str(cache_dir) if cache_dir else None),
        benchmark_note='Official test/validation splits are not downloaded into this training package.',
        hashes={p.relative_to(tmp).as_posix():sha(p) for p in tmp.rglob('*') if p.is_file()})
    save(tmp/'publisher_policy.json',report)
    tmp.replace(target)
    if metadata_root:
        save(metadata_root/'publisher_policy.json',report)
        shutil.copyfile(target/'ATTRIBUTION.json',metadata_root/'ATTRIBUTION.json')
        for local in (target/'publisher_documents').rglob('*'):
            if local.is_file():
                out=metadata_root/'publisher_documents'/local.relative_to(target/'publisher_documents')
                out.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(local,out)
    print('\nDESCARGA SELECCIONADA COMPLETADA:',target)
    print('Fuentes completadas:',len(entries),'| fuentes omitidas:',len(failures))
    print('Registros:',sum(c['documents'] for c in counts.values()))
    print('Muestra serializada:',round(total_bytes/1024**2,2),'MiB | ubicación:',target)
    print('Revisa este resumen guardado. Es trazabilidad documental, no certificación legal automática.')
    return target


def activate_selected(package,pipeline,persistent_root=None):
    """Activate published-license policy transparently; do not fabricate human approvals."""
    package=Path(package)
    report=json.loads((package/'publisher_policy.json').read_text(encoding='utf-8'))
    if report.get('type')!=POLICY_VERSION:raise RuntimeError('Unknown package policy')
    for name,expected in report['hashes'].items():
        if sha(package/name)!=expected:raise RuntimeError('Package changed: '+name)
    base=package.parents[2]
    storage_options={}
    if persistent_root:
        persistent_root=Path(persistent_root)
        storage_options=dict(checkpoint_root=str(persistent_root/'checkpoints'),report_root=str(persistent_root/'reports'))
    run=pipeline.configure(base,package/'approved',package/'publisher_policy.json',
        session=package.name,seq_len=512,batch_size=1,accumulation=8,max_steps=1000,save_every=100,**storage_options)
    return run,pipeline.prepare(run)
