"""Make a separate local training session from verified prepared artifacts; no Drive auth."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def prepare_local_session(original_run, pipeline):
    original_run=Path(original_run)
    cfg=pipeline.read_json(original_run/'config.json')
    base=Path(cfg['base']).resolve()
    if base.is_relative_to(Path('/content/drive').resolve()):
        raise ValueError('La copia de trabajo debe estar en disco local, fuera de Drive.')
    if not original_run.resolve().is_relative_to(base):
        raise ValueError('Sesion fuera de su proyecto')
    session=cfg['session']+'_manual'
    target=base/'training/pipeline_v2'/session
    options={k:v for k,v in cfg.items() if k not in ('base','source_dir','rights_csv','session')}
    options.update(checkpoint_root=str(target/'checkpoints'),report_root=str(target/'reports'))
    run=pipeline.configure(base,cfg['source_dir'],cfg['rights_csv'],session=session,**options)
    for stage in ('corpus','tokenizer','tokens'):
        source,report=pipeline.check_artifact(original_run,stage)
        expected=dict(report)
        if stage=='corpus':expected['config_sha256']=pipeline.digest(run/'config.json')
        else:expected['corpus_manifest_sha256']=pipeline.digest(run/'corpus/manifest.json')
        destination=run/stage
        if destination.exists():
            _,present=pipeline.check_artifact(run,stage)
            if present!=expected:raise RuntimeError('La copia local ya contiene otra version: '+stage)
            continue
        temporary=run/(stage+'.partial')
        if temporary.exists():
            raise RuntimeError('Hay una copia incompleta; se conserva para revisar: '+str(temporary))
        shutil.copytree(source,temporary)
        pipeline.save_json(temporary/'manifest.json',expected)
        for name,digest in expected['hashes'].items():
            if pipeline.digest(temporary/name)!=digest:raise RuntimeError('Copia incompleta: '+name)
        temporary.replace(destination)
    lineage=dict(type='phoenix-local-session-v1',original_run=str(original_run),
        original_config_sha256=pipeline.digest(original_run/'config.json'),
        local_config_sha256=pipeline.digest(run/'config.json'),
        data_files_unchanged=True,tokenizer_unchanged=True,
        checkpoint_storage='ephemeral runtime disk; download backup manually',
        original_checkpoints_imported=False)
    pipeline.save_json(run/'local_session_lineage.json',lineage)
    print('Copia local lista:',run)
    print('Dataset, tokenizador e IDs conservan los mismos bytes.')
    print('Checkpoints TEMPORALES:',run/'checkpoints')
    return run


def save_local_backup(run, dataset_zip, output_dir):
    """Back up the input ZIP and every completed checkpoint. No torch.load, no Drive."""
    run,dataset_zip,output_dir=Path(run),Path(dataset_zip),Path(output_dir)
    files={'dataset_tokenizer.zip':dataset_zip,'session/config.json':run/'config.json'}
    for stage in ('corpus','tokenizer','tokens'):
        files['session/'+stage+'_manifest.json']=run/stage/'manifest.json'
    for directory in ('checkpoints','reports'):
        if (run/directory).exists():
            for path in (run/directory).rglob('*'):
                if path.is_file() and not path.name.endswith(('.partial','.tmp')):
                    files[directory+'/'+path.relative_to(run/directory).as_posix()]=path
    if 'checkpoints/last.pt' not in files:raise RuntimeError('No hay checkpoint last.pt; primero entrena al menos hasta el primer guardado.')
    manifest=dict(format='phoenix-manual-backup-v1',session=run.name,
        hashes={name:file_sha(path) for name,path in files.items()})
    fingerprint=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:16]
    output_dir.mkdir(parents=True,exist_ok=True)
    output=output_dir/('Phoenix_entrenamiento_manual_'+fingerprint+'.zip')
    temporary=output.with_suffix('.zip.tmp')
    # Checkpoints are already serialized; store without compression for a faster backup.
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_STORED) as z:
        z.writestr('manual_backup_manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        for name,path in files.items():z.write(path,name)
    inspect_manual_backup(temporary)
    temporary.replace(output)
    print('Backup local:',output,'| MiB:',round(output.stat().st_size/1024**2,2))
    return output


def inspect_manual_backup(archive):
    from pathlib import PurePosixPath
    with zipfile.ZipFile(archive) as z:
        entries=z.infolist()
        names=[item.filename for item in entries]
        if len(names)!=len(set(names)):raise ValueError('Nombres duplicados en el backup')
        if sum(item.file_size for item in entries)>3*1024**3:raise ValueError('Backup mayor de 3 GiB')
        for item in entries:
            path=PurePosixPath(item.filename)
            if path.is_absolute() or '..' in path.parts or '\\' in item.filename or ':' in item.filename:
                raise ValueError('Ruta no permitida en backup')
            if ((item.external_attr>>16)&0o170000)==0o120000:raise ValueError('Enlace no permitido')
        if z.getinfo('manual_backup_manifest.json').file_size>8*1024**2:raise ValueError('Manifiesto demasiado grande')
        manifest=json.loads(z.read('manual_backup_manifest.json'))
        if manifest.get('format')!='phoenix-manual-backup-v1':raise ValueError('Backup no reconocido')
        if set(names)!=set(manifest['hashes'])|{'manual_backup_manifest.json'}:raise ValueError('Manifiesto incompleto')
        for name,expected in manifest['hashes'].items():
            if name not in ('dataset_tokenizer.zip','session/config.json') and not name.startswith(('session/','checkpoints/','reports/')):
                raise ValueError('Archivo no permitido: '+name)
            h=hashlib.sha256()
            with z.open(name) as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
            if h.hexdigest()!=expected:raise RuntimeError('Backup modificado: '+name)
    return manifest


def dataset_from_upload(uploaded_zip, scratch):
    """Accept either the original dataset export or a previous manual checkpoint backup."""
    uploaded_zip,scratch=Path(uploaded_zip),Path(scratch)
    with zipfile.ZipFile(uploaded_zip) as z:
        if 'manual_backup_manifest.json' not in z.namelist():return uploaded_zip,None
    manifest=inspect_manual_backup(uploaded_zip)
    scratch.mkdir(parents=True,exist_ok=True)
    dataset=scratch/('dataset_'+manifest['hashes']['dataset_tokenizer.zip'][:16]+'.zip')
    if dataset.exists() and file_sha(dataset)!=manifest['hashes']['dataset_tokenizer.zip']:
        raise RuntimeError('Ya existe otra copia del dataset')
    if not dataset.exists():
        with zipfile.ZipFile(uploaded_zip) as z,z.open('dataset_tokenizer.zip') as source:
            temporary=dataset.with_suffix('.zip.tmp')
            with temporary.open('wb') as out:shutil.copyfileobj(source,out)
            if file_sha(temporary)!=manifest['hashes']['dataset_tokenizer.zip']:raise RuntimeError('Copia incompleta del dataset')
            temporary.replace(dataset)
    return dataset,uploaded_zip


def restore_local_checkpoints(backup,run):
    """Require identical fork config/manifests; never replace conflicting local weights."""
    manifest=inspect_manual_backup(backup)
    run=Path(run)
    if manifest['session']!=run.name:raise RuntimeError('Backup de otra sesion')
    matches={'session/config.json':run/'config.json'}
    matches.update({'session/'+stage+'_manifest.json':run/stage/'manifest.json' for stage in ('corpus','tokenizer','tokens')})
    if any(file_sha(path)!=manifest['hashes'][name] for name,path in matches.items()):
        raise RuntimeError('El backup corresponde a otra configuracion o datos')
    destinations={}
    for name,expected in manifest['hashes'].items():
        if not name.startswith(('checkpoints/','reports/')):continue
        path=run/name
        if path.is_symlink() or not path.resolve().is_relative_to(run.resolve()):raise ValueError('Destino fuera de la sesion')
        if path.exists() and file_sha(path)!=expected:raise RuntimeError('Se conserva un archivo diferente: '+str(path))
        destinations[name]=path
    with zipfile.ZipFile(backup) as z:
        for name,path in destinations.items():
            if path.exists():continue
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_suffix(path.suffix+'.restore.tmp')
            with z.open(name) as source,temporary.open('wb') as out:shutil.copyfileobj(source,out)
            if file_sha(temporary)!=manifest['hashes'][name]:raise RuntimeError('Copia incompleta: '+name)
            temporary.replace(path)
    print('Checkpoints propios restaurados:',run/'checkpoints')
