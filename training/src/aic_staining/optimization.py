"""Explicit prefix-scaled AdamW and cosine schedules; no implicit model freezing."""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch


def build_scaled_adamw(model, settings: Mapping):
    scales = settings.get('parameter_lr_multipliers')
    if not isinstance(scales, Mapping) or not scales:
        raise ValueError('Require nonempty explicit parameter_lr_multipliers')
    for name, scale in scales.items():
        if (not isinstance(name, str) or not name or name == 'default'
                or isinstance(scale, bool) or not isinstance(scale, (float, int))
                or not math.isfinite(scale) or not 0 < scale <= 1):
            raise ValueError('Invalid parameter prefix or learning-rate multiplier')
    lr = float(settings['learning_rate'])
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError('Invalid base learning rate')
    betas = settings.get('betas', (0.9, 0.999))
    if (not isinstance(betas, (tuple, list)) or len(betas) != 2 or any(
            isinstance(b, bool) or not isinstance(b, (int, float))
            or not math.isfinite(b) or not 0 <= b < 1 for b in betas)):
        raise ValueError('AdamW betas must contain two finite values in [0, 1)')
    epsilon = settings.get('epsilon', 1e-8)
    weight_decay = settings.get('weight_decay', 0.0)
    for name, value in [('epsilon', epsilon), ('weight_decay', weight_decay)]:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise ValueError('Invalid AdamW ' + name)
    groups = {name: [] for name in ('default', *sorted(scales))}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        matches = [prefix for prefix in scales if name == prefix or name.startswith(prefix + '.')]
        if len(matches) > 1:
            raise ValueError('Overlapping learning-rate prefixes: ' + name)
        groups[matches[0] if matches else 'default'].append(parameter)
    if any(not groups[name] for name in scales):
        raise ValueError('A registered prefix matched no trainable parameters')
    parameters = [{'params': values, 'group_name': name, 'lr_scale': scales.get(name, 1.0),
                   'lr': lr * scales.get(name, 1.0)} for name, values in groups.items() if values]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=float(weight_decay),
                                  betas=tuple(float(b) for b in betas), eps=float(epsilon))
    return optimizer


def scaled_cosine_scheduler(optimizer, *, epochs: int, settings: Mapping):
    base = float(settings['learning_rate'])
    minimum = float(settings.get('minimum_learning_rate', 0.0))
    if epochs < 1 or not math.isfinite(minimum) or not 0 <= minimum <= base:
        raise ValueError('Invalid cosine horizon or minimum learning rate')
    ratio = minimum / base
    warmup = settings.get('warmup_epochs', 0)
    start_factor = float(settings.get('warmup_start_factor', 0.1))
    if type(warmup) is not int or not 0 <= warmup < epochs or not 0 < start_factor <= 1:
        raise ValueError('Invalid warmup schedule')
    def factor(step):
        if warmup and step < warmup:
            return start_factor + (1-start_factor)*step/warmup
        fraction = min(max(step-warmup, 0), epochs-warmup)/(epochs-warmup)
        return ratio + (1 - ratio) * (1 + math.cos(math.pi * fraction)) / 2
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def optimizer_group_summary(optimizer):
    return [{'name': group['group_name'], 'lr_scale': float(group['lr_scale']),
             'learning_rate': float(group['lr']), 'tensors': len(group['params']),
             'betas': list(group['betas']), 'epsilon': float(group['eps']),
             'weight_decay': float(group['weight_decay']),
             'parameters': sum(p.numel() for p in group['params'])}
            for group in optimizer.param_groups]


def scaled_smooth_step_scheduler(optimizer, *, epochs, steps_per_epoch, settings):
    """Cosine warmup and decay per optimizer update, with exact final-step floor."""
    base, minimum = settings['learning_rate'], settings['minimum_learning_rate']
    total = epochs * steps_per_epoch
    warmup = settings['warmup_epochs'] * steps_per_epoch
    start = settings['warmup_start_factor']
    if (type(steps_per_epoch) is not int or steps_per_epoch < 1 or
            total < 2 or not 0 <= warmup < total - 1 or
            not 0 <= minimum <= base or base <= 0 or not 0 < start <= 1):
        raise ValueError('Invalid smooth step schedule')
    ratio = minimum / base
    def factor(step):
        if warmup and step < warmup:
            return start + (1 - start) * (1 - math.cos(math.pi * step / warmup)) / 2
        fraction = min(max(step - warmup, 0), total - 1 - warmup) / (total - 1 - warmup)
        return ratio + (1 - ratio) * (1 + math.cos(math.pi * fraction)) / 2
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def capture_group_update_probe(optimizer):
    return {group['group_name']: [(p, p.detach().clone()) for p in
            sorted(group['params'], key=lambda p: p.numel())[:3]] for group in optimizer.param_groups}


def group_update_evidence(before):
    return {name: any(not torch.equal(p.detach(), original) for p, original in samples)
            for name, samples in before.items()}
