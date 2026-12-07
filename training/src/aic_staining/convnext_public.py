"""Strict Meta ConvNeXt V1 -> torchvision encoder weight mapping.

No architecture replacement, partial loading, network access or preprocessing change.
Source: https://github.com/facebookresearch/ConvNeXt (MIT).
"""
from __future__ import annotations

import re

import torch


PUBLIC_URL = 'https://dl.fbaipublicfiles.com/convnext/convnext_large_22k_1k_384.pth'
PUBLIC_SHA256 = 'd64923a8c9e799e31525996519e78e4035c8f06be9f7a346f227e8db33e0a4ac'
ENCODER_PREFIXES = {'stem', 'layer1', 'layer2', 'layer3', 'layer4'}
CLASSIFIER_KEYS = {'norm.weight', 'norm.bias', 'head.weight', 'head.bias'}


def public_key_to_model(key):
    if key in CLASSIFIER_KEYS:
        return None
    down = re.fullmatch(r'downsample_layers\.([0-3])\.([01])\.(weight|bias)', key)
    if down:
        stage, module, field = down.groups()
        prefix = 'stem.' if stage == '0' else f'layer{int(stage)+1}.0.'
        return prefix + module + '.' + field
    block = re.fullmatch(r'stages\.([0-3])\.(\d+)\.(gamma|(?:dwconv|norm|pwconv1|pwconv2)\.(?:weight|bias))', key)
    if block:
        stage, index, suffix = block.groups()
        if int(index) >= [3, 3, 27, 3][int(stage)]:
            raise ValueError(f'Unexpected ConvNeXt-Large block: {key}')
        prefix = 'layer1.' if stage == '0' else f'layer{int(stage)+1}.1.'
        if suffix == 'gamma':
            target = 'layer_scale'
        else:
            component, field = suffix.split('.')
            target = 'block.' + {'dwconv':'0', 'norm':'2', 'pwconv1':'3', 'pwconv2':'5'}[component] + '.' + field
        return prefix + index + '.' + target
    raise ValueError(f'Unrecognized public ConvNeXt key: {key}')


def load_public_encoder(model, state):
    target = model.state_dict()
    expected = {k for k in target if k.split('.')[0] in ENCODER_PREFIXES}
    mapped, omitted = {}, []
    for key, value in state.items():
        name = public_key_to_model(key)
        if name is None:
            omitted.append(key)
            continue
        if name not in expected or name in mapped or not isinstance(value, torch.Tensor):
            raise ValueError(f'Public encoder key mismatch: {key}')
        if key.endswith('.gamma'):
            if value.ndim != 1:
                raise ValueError(f'Unexpected public LayerScale shape: {key}')
            value = value[:, None, None]
        if target[name].shape != value.shape or not torch.isfinite(value).all():
            raise ValueError(f'Public encoder shape/nonfinite mismatch: {key}')
        mapped[name] = value
    if set(mapped) != expected or set(omitted) != CLASSIFIER_KEYS:
        raise ValueError(f'Incomplete public encoder/classifier schema: missing={sorted(expected-set(mapped))}')
    result = model.load_state_dict(mapped, strict=False)
    assert not result.unexpected_keys and set(result.missing_keys) == set(target) - expected
    return {'loaded_encoder_tensors':len(mapped), 'classification_only_omitted':sorted(omitted),
            'encoder_parameters':sum(p.numel() for n,p in model.named_parameters() if n in expected),
            'architecture_changed':False}
