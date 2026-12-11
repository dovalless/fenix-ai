"""Read-only checks before GPU training; persist a small readiness report."""
import array
import importlib.util
import json
from pathlib import Path
import sys


def training_readiness(run,pipeline):
    run=Path(run)
    cfg=pipeline.read_json(run/'config.json')
    corpus,corpus_report=pipeline.check_artifact(run,'corpus')
    tokdir,tok_report=pipeline.check_artifact(run,'tokenizer')
    tokens,token_report=pipeline.check_artifact(run,'tokens')
    if token_report.get('dtype')!='<u2':raise RuntimeError('Formato de IDs inesperado')
    if token_report['tokenizer_sha256']!=pipeline.digest(tokdir/'tokenizer.json'):
        raise RuntimeError('El tokenizador no corresponde a estos IDs')
    if token_report['corpus_manifest_sha256']!=pipeline.digest(corpus/'manifest.json'):
        raise RuntimeError('El corpus no corresponde a los IDs preparados')
    vocabulary=tok_report['vocab_size']
    measured={}
    for split in pipeline.SPLITS:
        path=tokens/f'{split}.bin'
        size=path.stat().st_size
        if size%2:raise RuntimeError('Archivo uint16 incompleto: '+split)
        count=size//2
        if count!=token_report['splits'][split]['tokens']:
            raise RuntimeError('El conteo de tokens no coincide: '+split)
        if count<=cfg['seq_len']:
            raise RuntimeError('Split demasiado pequeño para el contexto: '+split)
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(512*1024),b''):
                values=array.array('H');values.frombytes(chunk)
                if sys.byteorder!='little':values.byteswap()
                if max(values)>=vocabulary:raise RuntimeError('IDs fuera de vocabulario en '+split)
        measured[split]=count
    train_languages=token_report['splits']['train'].get('languages',{})
    target=('en','es','pt','fr','de','it','zh','ja')
    coverage={language:dict(documents=train_languages.get(language,{}).get('documents',0),
        tokens=train_languages.get(language,{}).get('tokens',0)) for language in target}
    weak=[language for language,counts in coverage.items() if counts['documents']<500]
    tasks={}
    for row in pipeline.records(corpus/'train.jsonl.gz'):
        task=str(row.get('task','unclassified'))
        tasks[task]=tasks.get(task,0)+1
    d=cfg['d_model'];kv=cfg['n_kv_heads']*(d//cfg['n_heads'])
    parameters=vocabulary*d+cfg['n_layers']*(2*d*d+2*d*kv+3*d*cfg['intermediate_size']+2*d)+d
    planned_tokens=cfg['max_steps']*cfg['seq_len']*cfg['batch_size']*cfg['accumulation']
    cuda_available=None;gpu=None;gpu_memory_gib=None
    if importlib.util.find_spec('torch'):
        import torch
        cuda_available=torch.cuda.is_available()
        if cuda_available:
            gpu=torch.cuda.get_device_name(0)
            gpu_memory_gib=round(torch.cuda.get_device_properties(0).total_memory/1024**3,2)
    report=dict(artifact_integrity_passed=True,pilot_data_ready=True,
        vocabulary=vocabulary,tokens=measured,training_documents_by_task=tasks,
        coverage_by_target_language=coverage,underrepresented_languages=weak,
        coverage_flag='Fewer than 500 train documents; engineering diagnostic, not a quality standard.',
        parameters=parameters,fp32_weights_mib=round(parameters*4/1024**2,2),
        planned_training_token_draws=planned_tokens,
        draws_to_dataset_tokens_ratio=round(planned_tokens/measured['train'],3),
        cuda_available=cuda_available,gpu=gpu,gpu_memory_gib=gpu_memory_gib,
        ready_for_gpu_pilot=bool(cuda_available),general_model_quality_demonstrated=False,
        arm_performance_demonstrated=False,instruction_finetuning_complete=False,
        checkpoint_path=str(pipeline.checkpoint_directory(run)))
    pipeline.save_evaluation(run,'training_readiness.json',report)
    print('INTEGRIDAD DE DATOS: PASS')
    print('Tokens por split:',measured)
    print('Tareas en entrenamiento:',tasks)
    print('Cobertura de los ocho idiomas objetivo:',coverage)
    print('Idiomas con menos de 500 documentos de entrenamiento:',weak)
    print('Parámetros:',f'{parameters:,}','| pesos FP32:',report['fp32_weights_mib'],'MiB')
    print('Presupuesto de tokens del piloto:',f'{planned_tokens:,}',
          '| relación con tokens disponibles:',report['draws_to_dataset_tokens_ratio'])
    print('GPU disponible:',cuda_available,'| GPU:',gpu,'| VRAM GiB:',gpu_memory_gib)
    if cuda_available:
        print('LISTO PARA EJECUTAR PASO 8 COMO PILOTO. La calidad general aún debe demostrarse.')
    else:
        print('DATOS LISTOS. PASO 8 requiere cambiar a una GPU de Colab.')
        print('En el nuevo runtime monta Drive y ejecuta INICIO V2, HOY 2, PASO 5C, PASO 6 y PASO 7 para reconstruir los temporales.')
    print('Reporte:',run/'training_readiness.json')
    return report
