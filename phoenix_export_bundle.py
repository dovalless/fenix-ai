"""Portable dataset/tokenizer snapshots. Standard library only; no weights or secrets."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def safe_relative(name):
    p = PurePosixPath(name)
    if not name or '\\' in name or ':' in name or p.is_absolute() or '..' in p.parts:
        raise ValueError('Ruta de archivo no permitida: ' + name)
    if p.as_posix() != name or name.endswith('/'):
        raise ValueError('Ruta no normalizada: ' + name)
    return p


def checked(root, names):
    root = Path(root).resolve()
    result = []
    for name, expected in names.items():
        safe_relative(name)
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Archivo fuera del proyecto: ' + name)
        if sha(path) != expected:
            raise RuntimeError('Integridad incorrecta: ' + str(path))
        result.append(path)
    return result


def export_bundle(run, package, output_dir, module_sources):
    """Export only completed, verified stages plus original provenance and Python modules."""
    run, package = Path(run).resolve(), Path(package).resolve()
    cfg = read(run / 'config.json')
    base = Path(cfg['base']).resolve()
    if not run.is_relative_to(base) or not package.is_relative_to(base):
        raise ValueError('Corpus y fuentes deben pertenecer al mismo proyecto')
    if Path(cfg['rights_csv']).resolve() != package / 'publisher_policy.json':
        raise RuntimeError('La sesion no corresponde al paquete seleccionado')
    if Path(cfg['source_dir']).resolve() != package / 'approved':
        raise RuntimeError('Carpeta de fuentes incorrecta')
    policy = read(package / 'publisher_policy.json')
    if policy.get('type') != 'publisher-selection-v1':
        raise RuntimeError('Politica de fuentes no reconocida')
    paths = [run / 'config.json', package / 'publisher_policy.json']
    paths += checked(package, policy['hashes'])
    reports = {}
    for stage in ('corpus', 'tokenizer', 'tokens'):
        root = run / stage
        report = read(root / 'manifest.json')
        reports[stage] = report
        paths += [root / 'manifest.json'] + checked(root, report['hashes'])
    corpus_hash = sha(run / 'corpus/manifest.json')
    if reports['corpus']['config_sha256'] != sha(run / 'config.json'):
        raise RuntimeError('La configuracion no corresponde al corpus')
    if reports['corpus']['rights_matrix_sha256'] != sha(package / 'publisher_policy.json'):
        raise RuntimeError('La politica no corresponde al corpus')
    if any(reports[s]['corpus_manifest_sha256'] != corpus_hash for s in ('tokenizer', 'tokens')):
        raise RuntimeError('Las etapas no corresponden al mismo corpus')
    if reports['tokens']['tokenizer_sha256'] != sha(run / 'tokenizer/tokenizer.json'):
        raise RuntimeError('Los IDs no corresponden al tokenizador')
    for split in ('train', 'validation', 'test'):
        if (run / 'tokens' / (split + '.bin')).stat().st_size != 2 * reports['tokens']['splits'][split]['tokens']:
            raise RuntimeError('Conteo de tokens incorrecto: ' + split)
    files = {'workspace/' + p.relative_to(base).as_posix(): p for p in paths}
    modules = {}
    for name, source in module_sources.items():
        safe_relative(name)
        if '/' in name or not name.endswith('.py'):
            raise ValueError('Nombre de modulo incorrecto')
        modules['modules/' + name] = source.encode('utf-8')
    hashes = {name: sha(path) for name, path in files.items()}
    hashes.update({name: hashlib.sha256(data).hexdigest() for name, data in modules.items()})
    manifest = dict(format='phoenix-dataset-tokenizer-v1', workspace_base=str(base),
        run_relative=run.relative_to(base).as_posix(), package_relative=package.relative_to(base).as_posix(),
        vocabulary=reports['tokenizer']['vocab_size'], counts=reports['corpus']['counts'],
        tokens={s: reports['tokens']['splits'][s]['tokens'] for s in ('train', 'validation', 'test')},
        hashes=hashes, includes_model_weights=False, legal_certification=False)
    payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2).encode('utf-8')
    fingerprint = hashlib.sha256(payload).hexdigest()[:16]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / ('Phoenix_dataset_tokenizer_' + fingerprint + '.zip')
    # Build outside Drive, then copy once. Existing exports are verified before reuse.
    if not archive.exists():
        with tempfile.TemporaryDirectory(prefix='phoenix_export_') as temp:
            local = Path(temp) / archive.name
            with zipfile.ZipFile(local, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
                z.writestr('bundle_manifest.json', payload)
                for name, path in sorted(files.items()):
                    z.write(path, name)
                for name, data in sorted(modules.items()):
                    z.writestr(name, data)
            inspect_bundle(local)
            temporary = archive.with_suffix('.zip.tmp')
            shutil.copyfile(local, temporary)
            if sha(temporary) != sha(local):
                raise RuntimeError('La copia del ZIP no coincide; no se publico')
            temporary.replace(archive)
    saved = inspect_bundle(archive)
    if saved != manifest:
        raise RuntimeError('El archivo existente no corresponde a esta exportacion')
    standalone = output_dir / ('Phoenix_' + fingerprint + '_tokenizer.json')
    original = run / 'tokenizer/tokenizer.json'
    if standalone.exists() and sha(standalone) != sha(original):
        raise RuntimeError('El tokenizador exportado fue modificado')
    if not standalone.exists():
        temporary = standalone.with_suffix('.json.tmp')
        shutil.copyfile(original, temporary)
        if sha(temporary) != sha(original):
            raise RuntimeError('Copia incompleta del tokenizador')
        temporary.replace(standalone)
    print('ZIP listo:', archive, '| MiB:', round(archive.stat().st_size / 1024**2, 2))
    print('Tokenizador independiente:', standalone)
    print('Vocabulario:', manifest['vocabulary'], '| tokens:', manifest['tokens'])
    print('Sin pesos del modelo. Incluye fuentes, atribuciones, corpus, tokenizador, IDs y codigo.')
    return archive


def inspect_bundle(archive):
    """Verify checksums and archive paths before extracting anything."""
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        names = [item.filename for item in entries]
        if len(names) != len(set(names)):
            raise ValueError('El ZIP contiene nombres duplicados')
        for item in entries:
            safe_relative(item.filename)
            if ((item.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError('El ZIP contiene un enlace simbolico')
        if sum(item.file_size for item in entries) > 2 * 1024**3:
            raise ValueError('El ZIP excede el limite de 2 GiB descomprimidos')
        if z.getinfo('bundle_manifest.json').file_size > 8 * 1024**2:
            raise ValueError('Manifiesto demasiado grande')
        manifest = json.loads(z.read('bundle_manifest.json'))
        if manifest.get('format') != 'phoenix-dataset-tokenizer-v1':
            raise ValueError('Formato no reconocido')
        safe_relative(manifest['run_relative'])
        safe_relative(manifest['package_relative'])
        if set(names) != set(manifest['hashes']) | {'bundle_manifest.json'}:
            raise ValueError('Los archivos no coinciden con el manifiesto')
        for name, expected in manifest['hashes'].items():
            if not name.startswith(('workspace/', 'modules/')):
                raise ValueError('Destino no permitido: ' + name)
            h = hashlib.sha256()
            with z.open(name) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(block)
            if h.hexdigest() != expected:
                raise RuntimeError('Archivo modificado en ZIP: ' + name)
    return manifest


def restore_bundle(archive, destination_base):
    """Restore to the original base path to preserve immutable config and manifests."""
    manifest = inspect_bundle(archive)
    base = Path(destination_base).resolve()
    if base != Path(manifest['workspace_base']).resolve():
        raise ValueError('Restaura en la misma ruta de /content indicada en el manifiesto')
    destinations = {}
    for name, expected in manifest['hashes'].items():
        prefix, relative = name.split('/', 1)
        root = base if prefix == 'workspace' else base / 'portable_modules'
        target = root / relative
        if target.is_symlink() or not target.resolve().is_relative_to(root.resolve()):
            raise ValueError('Destino fuera del proyecto')
        if target.exists() and sha(target) != expected:
            raise RuntimeError('Existe un archivo diferente; se conserva: ' + str(target))
        destinations[name] = target
    with zipfile.ZipFile(archive) as z:
        for name, target in destinations.items():
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as source, target.with_suffix(target.suffix + '.restore.tmp').open('wb') as out:
                shutil.copyfileobj(source, out)
            temporary = target.with_suffix(target.suffix + '.restore.tmp')
            if sha(temporary) != manifest['hashes'][name]:
                raise RuntimeError('Restauracion incompleta: ' + name)
            temporary.replace(target)
    run = base / manifest['run_relative']
    package = base / manifest['package_relative']
    print('Restaurado y verificado:', run)
    return run, package, base / 'portable_modules'
