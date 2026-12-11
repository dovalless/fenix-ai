"""Recover a prepared session after Colab runtime changes, without requiring CUDA."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def ensure_cpu_dependencies():
    required = ('datasets', 'huggingface_hub', 'tokenizers', 'numpy')
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', *missing])


def selected_hashes(policy):
    return {item['file_path']: item['sha256'] for item in policy.get('selected_files', [])}


def recover_prepared(base, drive_project, session, pipeline, sources, bundles,
                     dependencies=ensure_cpu_dependencies):
    """Reuse local stages, restore a matching ZIP, or rebuild from persisted source revisions.

    Returns (run, source_package, restored_module_directory_or_None, recovery_mode).
    Stops on changed samples or existing conflicting artifacts; never removes files.
    """
    base, drive_project = Path(base), Path(drive_project)
    if not drive_project.parent.is_dir():
        raise RuntimeError('Monta Drive antes de intentar recuperar el trabajo.')
    if not session or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in session):
        raise ValueError('Nombre de sesion invalido')
    base.mkdir(parents=True, exist_ok=True)
    run = base / 'training/pipeline_v2' / session
    if all((run / stage / 'manifest.json').is_file() for stage in ('corpus', 'tokenizer', 'tokens')):
        cfg = pipeline.read_json(run / 'config.json')
        print('Reutilizando las tres etapas preparadas:', run)
        return run, Path(cfg['rights_csv']).parent, None, 'local'
    exports = drive_project / 'exports'
    candidates = sorted(exports.glob('Phoenix_dataset_tokenizer_*.zip'),
                        key=lambda p: p.stat().st_mtime, reverse=True) if exports.exists() else []
    for archive in candidates:
        manifest = bundles.inspect_bundle(archive)
        if (manifest['run_relative'] != run.relative_to(base).as_posix()
                or Path(manifest['workspace_base']) != base):
            continue
        print('Recuperando exportacion de Drive:', archive)
        restored_run, package, modules = bundles.restore_bundle(archive, base)
        return restored_run, package, modules, 'zip'
    print('No hay un ZIP compatible. Se reconstruiran las etapas que falten en CPU.')
    print('Esto puede tardar y utiliza internet; no inicia entrenamiento del modelo.')
    dependencies()
    metadata = drive_project / 'training_metadata' / session
    metadata.mkdir(parents=True, exist_ok=True)
    # Keep the baseline across retries: the collector refreshes publisher_policy.json.
    baseline = metadata / 'reconstruction_expected_policy.json'
    current_policy = metadata / 'publisher_policy.json'
    if not baseline.exists() and current_policy.exists():
        pipeline.save_json(baseline, json.loads(current_policy.read_text(encoding='utf-8')))
    previous_path = baseline if baseline.exists() else current_policy
    previous = json.loads(previous_path.read_text(encoding='utf-8')) if previous_path.exists() else None
    package = sources.collect_selected(base, package=session, metadata_root=metadata,
                                       cache_dir=Path('/content/phoenix_hf_cache'))
    current = json.loads((package / 'publisher_policy.json').read_text(encoding='utf-8'))
    comparison = dict(previous_sample_available=previous is not None,
                      previous_selected_hashes=selected_hashes(previous) if previous else None,
                      reconstructed_selected_hashes=selected_hashes(current))
    comparison['same_selected_files'] = (comparison['previous_selected_hashes'] == comparison['reconstructed_selected_hashes']
                                         if previous else None)
    metadata.mkdir(parents=True, exist_ok=True)
    pipeline.save_json(metadata / 'reconstruction_comparison.json', comparison)
    if previous is not None and not comparison['same_selected_files']:
        raise RuntimeError('La muestra reconstruida difiere de la anterior. Se guardo reconstruction_comparison.json; no se entrenara ni se reemplazara el corpus anterior.')
    run, _ = sources.activate_selected(package, pipeline,
        persistent_root=drive_project / 'training_persistent' / session)
    pipeline.tokenizer_stage(run)
    pipeline.tokenize_stage(run)
    print('Etapas preparadas. Coincidencia con las fuentes anteriores:', comparison['same_selected_files'])
    return run, package, None, 'reconstructed'
