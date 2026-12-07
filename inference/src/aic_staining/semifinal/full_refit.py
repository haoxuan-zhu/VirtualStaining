"""Explicit final refit of development Train+Val; never a validation result."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import PurePosixPath

from .contracts import (check_split, keys, read_json, require, sha256,
                        validate_manifest, validate_markers)


def manifest_bytes(manifest):
    return (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def validate_full_refit(config):
    ref = config['full_refit']
    keys(ref, ('authorization', 'development_train_sha256', 'development_val_sha256',
               'development_train_samples', 'development_val_samples', 'total_samples',
               'fixed_markers', 'export_epoch', 'export_kind', 'learning_rate_schedule'), 'full refit')
    require(ref['authorization'] == 'user_20261031_full_from_public', 'Undeclared full-refit authorization')
    require(config['validation'] is None and config['training']['validation_every'] is None,
            'Full refit has no held-out validation')
    require(set(config['phases']) == {'direct'} and
            not any(k in config for k in ('refinement', 'dapi_pretraining')),
            'Full refit starts from public initialization without task weights or teachers')
    require('sam' not in config['training'] and 'dense_validation_from' not in config['training'] and
            config['training']['retain_epochs'] == [] and not config['data']['drop_last'],
            'Use the registered complete-data final-EMA workflow')
    phase = config['phases']['direct']
    require(ref['export_epoch'] == phase['stop_after_epoch'] <= phase['schedule_epochs'] and
            ref['export_kind'] == 'ema', 'Export only the predeclared final EMA')
    require(ref['learning_rate_schedule'] == 'optimizer_step_smooth_cosine_v1', 'Unknown full-refit schedule')
    validate_markers(ref['fixed_markers'])
    require(all(len(v) == 1 for v in ref['fixed_markers'].values()), 'Full refit retains one-to-one targets')
    for name in ('development_train_sha256', 'development_val_sha256'):
        require(isinstance(ref[name], str) and len(ref[name]) == 64 and
                all(c in '0123456789abcdef' for c in ref[name]), 'Invalid source manifest hash')
    for name in ('development_train_samples', 'development_val_samples', 'total_samples'):
        require(type(ref[name]) is int and ref[name] > 0, 'Invalid refit sample count')
    require(ref['total_samples'] == ref['development_train_samples'] + ref['development_val_samples'],
            'Full refit must include both complete development partitions')


def merge_development_manifests(config, train_path, val_path):
    """Verify original immutable manifests, then merge from the first update."""
    validate_full_refit(config)
    ref = config['full_refit']
    require(sha256(train_path) == ref['development_train_sha256'] and
            sha256(val_path) == ref['development_val_sha256'], 'Development manifest identity changed')
    train, val = read_json(train_path), read_json(val_path)
    check_split(train, val)
    for part, expected in ((train, ref['development_train_samples']), (val, ref['development_val_samples'])):
        require(len(part['samples']) == expected, 'Incomplete development partition')
        for row in part['samples']:
            require(set(row['targets']) == set(ref['fixed_markers'][row['organ']]), 'Changed supervision')
            for name in (row['input'], *row['targets'].values()):
                require('test' not in [p.lower() for p in PurePosixPath(name).parts],
                        'Test paths cannot enter final refit')
    merged = dict(schema_version=1, split='train',
                  source='Final refit: complete original development Train and Val; no held-out score',
                  samples=copy.deepcopy(train['samples'] + val['samples']))
    validate_manifest(merged, 'train')
    require(len(merged['samples']) == ref['total_samples'], 'Incomplete merged data')
    return merged, dict(
        full_refit=copy.deepcopy(ref),
        train_manifest_sha256=hashlib.sha256(manifest_bytes(merged)).hexdigest(),
        train_source=merged['source'], train_samples=len(merged['samples']),
        validation=None, validation_manifest_sha256=None, validation_counts=None,
        selection_policy='predeclared_final_epoch_ema_no_validation',
        former_validation_used_for_training=True, test_used_for_training=False)
