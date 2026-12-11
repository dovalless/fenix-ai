"""Restore verified training code/data from the user's Drive export after kernel changes."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile


def load_exact_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError('No se pudo cargar el modulo: ' + str(path))
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def restore_training_runtime(drive_project='/content/drive/MyDrive/Phoenix-AI',
                             base='/content/Phoenix-AI-working',
                             session='stream_science_v2', archive=None):
    """Load modules by exact path, not notebook sys.path state; do not train or change config."""
    drive_project, base = Path(drive_project), Path(base)
    if not archive and not drive_project.parent.is_dir():
        raise RuntimeError('Monta Drive con drive.mount antes de recuperar el runtime.')
    expected_run = 'training/pipeline_v2/' + session
    if archive:
        candidates = [Path(archive)]
    else:
        candidates = sorted((drive_project / 'exports').glob('Phoenix_dataset_tokenizer_*.zip'),
                            key=lambda p: p.stat().st_mtime, reverse=True)
    selected = None
    required = ('phoenix_export_bundle', 'phoenix_pipeline_v2', 'phoenix_model_v2')
    for candidate in candidates:
        with zipfile.ZipFile(candidate) as z:
            info = z.getinfo('bundle_manifest.json')
            if info.file_size > 8 * 1024**2:
                raise ValueError('Manifiesto demasiado grande')
            manifest = json.loads(z.read(info))
            if (manifest.get('format') != 'phoenix-dataset-tokenizer-v1'
                or manifest.get('run_relative') != expected_run
                or Path(manifest['workspace_base']).resolve() != base.resolve()):
                if archive:
                    raise RuntimeError('El ZIP elegido no corresponde a esta sesion y ruta.')
                continue
            payloads = {}
            for name in required:
                key = 'modules/' + name + '.py'
                if key not in manifest.get('hashes', {}) or key not in z.namelist():
                    raise RuntimeError('Falta ' + key + ' en el ZIP. Exporta de nuevo desde el notebook original.')
                if z.getinfo(key).file_size > 4 * 1024**2:
                    raise ValueError('Modulo demasiado grande: ' + key)
                payload = z.read(key)
                if hashlib.sha256(payload).hexdigest() != manifest['hashes'][key]:
                    raise RuntimeError('El codigo del ZIP fue modificado: ' + key)
                compile(payload, key, 'exec')
                payloads[name] = payload
            selected = candidate
            break
    if selected is None:
        raise FileNotFoundError('No hay un ZIP compatible en Phoenix-AI/exports. Ejecuta antes la exportacion del notebook original.')
    # Bootstrap only the checksum-verified standard-library exporter. It verifies the full
    # archive and protects existing files before restoring the actual snapshot modules.
    loader_dir = base / 'runtime_loader'
    loader_dir.mkdir(parents=True, exist_ok=True)
    exporter = loader_dir / 'phoenix_export_bundle.py'
    exporter.write_bytes(payloads['phoenix_export_bundle'])
    bundles = load_exact_module('phoenix_export_bundle', exporter)
    run, package, module_dir = bundles.restore_bundle(selected, base)
    for name, payload in payloads.items():
        actual = (module_dir / (name + '.py')).read_bytes()
        if hashlib.sha256(actual).digest() != hashlib.sha256(payload).digest():
            raise RuntimeError('El modulo restaurado no coincide: ' + name)
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    model = load_exact_module('phoenix_model_v2', module_dir / 'phoenix_model_v2.py')
    pipeline = load_exact_module('phoenix_pipeline_v2', module_dir / 'phoenix_pipeline_v2.py')
    print('Modulo del modelo cargado:', model.__file__)
    print('ZIP recuperado:', selected)
    print('Sesion lista:', run)
    return run, pipeline, model, selected
