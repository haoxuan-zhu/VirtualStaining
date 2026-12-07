"""Train-only squared block-mean residual on the final prediction.

For disjoint 4x4 blocks this is the per-pixel energy of the block-constant
orthogonal projection of the residual. It targets coherent intensity error,
not sharpness. No target mutation and no inference filtering are performed.
"""
import torch
from torch.nn import functional as F


def block_mean_mse_per_image(prediction, target):
    if (prediction.ndim != 4 or prediction.shape != target.shape or
            prediction.numel() == 0 or any(v % 4 for v in prediction.shape[-2:])):
        raise ValueError("Regional loss requires nonempty aligned NCHW with sides divisible by4")
    if not prediction.is_floating_point() or not target.is_floating_point():
        raise ValueError("Regional loss requires floating-point tensors")
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        residual = prediction.float() - target.detach().float()
        return F.avg_pool2d(residual, 4, 4).square().flatten(1).mean(1)
