"""Validate an explicitly registered completed DAPI source without rewriting it."""
import math
from .configuration import initializer_path, load_config
from .contracts import code_fingerprint, read_json, require, sha256


def dapi_source_identity(config, config_path):
    settings = config['dapi_pretraining']
    reuse = settings.get('reuse_source')
    if reuse is None:
        return dict(configuration_sha256=sha256(config_path), code_sha256=code_fingerprint())
    source_path = initializer_path(config_path, reuse['configuration_path'])
    require(sha256(source_path) == reuse['configuration_sha256'], 'DAPI source configuration changed')
    original = load_config(source_path, execution=True)
    source_settings = original['dapi_pretraining']
    require('reuse_source' not in source_settings, 'Nested DAPI reuse is not allowed')
    for field in ('model', 'initialization', 'optimizer'):
        require(original[field] == config[field], 'DAPI source recipe differs: ' + field)
    recipe = lambda value: {k: v for k, v in value.items() if k not in ('reuse_source', 'encoder_path')}
    require(recipe(settings) == recipe(source_settings), 'DAPI pretraining recipe differs')
    encoder = initializer_path(config_path, settings['encoder_path'])
    source_encoder = initializer_path(source_path, source_settings['encoder_path'])
    require(encoder.resolve(strict=True) == source_encoder.resolve(strict=True), 'DAPI source path differs')
    require(sha256(encoder) == reuse['encoder_sha256'], 'DAPI source checkpoint changed')
    receipt = read_json(encoder.with_suffix('.json'))
    source = receipt['provenance']
    require(receipt['sha256'] == reuse['encoder_sha256'] and
            source['configuration_sha256'] == reuse['configuration_sha256'] and
            source['code_sha256'] == reuse['code_sha256'], 'DAPI source identity differs')
    require(source['kind'] == 'train_dapi_masked_encoder' and source['root_seed'] == 2026 and
            source['train_manifest_sha256'] == '8fd16e4632272a849802c05562ec95d4f41950d11441608cb07b133149171fff' and
            source['train_images'] == 8180 and source['initialization'] == config['initialization'] and
            source['epochs'] == settings['epochs'] and source['optimizer_steps'] == 256 * settings['epochs'] and
            source['validation_used'] is False and source['test_used'] is False and
            source['marker_targets_used'] is False, 'DAPI source training scope differs')
    completed = read_json(encoder.parent / 'progress.json')
    require(completed['state'] == 'completed' and completed['epochs'] == settings['epochs'] and
            completed['optimizer_steps'] == 256 * settings['epochs'] and
            completed['encoder_sha256'] == reuse['encoder_sha256'] and completed['test_used'] is False,
            'DAPI source budget is incomplete')
    rows = sorted(encoder.parent.glob('epoch-*.json'))
    require([p.name for p in rows] == [f'epoch-{e:03d}.json' for e in range(1, settings['epochs'] + 1)],
            'DAPI source epoch gap')
    for epoch, path in enumerate(rows, 1):
        row = read_json(path)
        require(row['epoch'] == epoch and row['trained_images'] == 8180 and row['dropped_images'] == 0 and
                row['optimizer_steps'] == 256 * epoch and math.isfinite(row['mean_masked_l1']),
                'DAPI source epoch invalid')
    return dict(configuration_sha256=reuse['configuration_sha256'], code_sha256=reuse['code_sha256'],
                encoder_sha256=reuse['encoder_sha256'], reused=True, completed_epochs=settings['epochs'])
