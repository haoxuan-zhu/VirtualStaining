"""Opt-in robust pixel regression; default MSE and evaluation remain unchanged."""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch.nn import functional as F


def resolve_pixel_huber_delta(config: Mapping) -> float | None:
    loss = config['loss']
    settings = loss.get('pixel_objective')
    if settings is None:
        return None
    if (not isinstance(settings, Mapping) or set(settings) != {'name', 'delta'}
            or settings['name'] != 'mse_matched_huber'):
        raise ValueError('pixel_objective requires mse_matched_huber and delta')
    if isinstance(settings['delta'], bool):
        raise ValueError('Huber delta must be numeric')
    delta = float(settings['delta'])
    if not math.isfinite(delta) or not 0 < delta <= 1:
        raise ValueError('Huber delta must lie in (0,1] for normalized intensities')
    if any(loss.get(k) for k in ('score_objective', 'competition_proxy_divisor',
            'translation_robust_mse', 'pyramid_l1_weight', 'marker_weights')):
        raise ValueError('Robust pixel objective cannot combine with another primary objective')
    if float(loss.get('strong_positive_mse_weight', 1)) != 1:
        raise ValueError('Robust pixel objective requires unweighted pixels')
    if any(config.get('training', {}).get(k) for k in ('sam', 'gamma_marginal')):
        raise ValueError('Robust pixel objective is not supported by alternate forward replays')
    if config.get('data', {}).get('supertile', {}).get('mode') != 'native_marker_finetune':
        raise ValueError('Robust pixel study requires native single-marker fine-tuning')
    if len(config.get('data', {}).get('markers', [])) != 1:
        raise ValueError('Robust pixel study requires one target marker')
    return delta


def primary_pixel_error(prediction: torch.Tensor, target: torch.Tensor,
                        huber_delta: float | None) -> torch.Tensor:
    """Twice standard Huber matches MSE exactly in its small-error region."""
    if huber_delta is None:
        return (prediction - target).square()
    if prediction.shape != target.shape:
        raise ValueError('Pixel regression requires equal prediction and target shapes')
    return 2 * F.huber_loss(prediction, target, reduction='none', delta=huber_delta)


@torch.no_grad()
def huber_probe_summary(prediction: torch.Tensor, target: torch.Tensor, delta: float) -> dict:
    error = (prediction.detach().float() - target.detach().float())
    squared = error.square()
    robust = primary_pixel_error(prediction.detach().float(), target.detach().float(), delta)
    tail = error.abs() > delta
    total = float(squared.sum())
    return dict(name='mse_matched_huber', delta=delta,
        finite=bool(torch.isfinite(robust).all()),
        tail_pixel_fraction=float(tail.float().mean()),
        tail_squared_error_fraction=float(squared[tail].sum()) / total if total else 0.,
        mse=float(squared.mean()), robust_mean=float(robust.mean()),
        pixel_output_gradient_cap=2 * delta)
