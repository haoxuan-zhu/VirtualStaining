"""Train-only log focal frequency loss, never part of the inference path.

Reference: Zhang et al., Log Focal Frequency Loss for Bioimage Restoration,
ISBI 2026, https://arxiv.org/abs/2601.20878. Implements the published objective
with the released numerical stabilizers and detached spectral weights. An
unshifted FFT is equivalent to fftshift followed by a centered DC mask.
Returns per-image means so the caller retains its existing population weights.
Targets are read unchanged; no image correction or pseudo-target is produced.
"""
import torch


def log_focal_frequency_per_image(prediction, target, *, alpha=1., epsilon=1e-8):
    if prediction.ndim != 4 or prediction.shape != target.shape or prediction.numel() == 0:
        raise ValueError('LFFL requires nonempty aligned NCHW tensors')
    if not prediction.is_floating_point() or not target.is_floating_point():
        raise ValueError('LFFL requires floating point tensors')
    # FFT and small stabilizers must not run in the model's BF16 autocast.
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        predicted = torch.fft.fft2(prediction.float(), norm='ortho')
        actual = torch.fft.fft2(target.detach().float(), norm='ortho')
        with torch.no_grad():
            real = (predicted.real.abs() + epsilon).log() - (actual.real.abs() + epsilon).log()
            imaginary = (predicted.imag.abs() + epsilon).log() - (actual.imag.abs() + epsilon).log()
            weights = (real.square() + imaginary.square() + epsilon).sqrt().pow(alpha)
            weights[..., 0, 0] = 0
        difference = predicted - actual
        magnitude = (difference.real.square() + difference.imag.square() + epsilon).sqrt()
        return (weights * magnitude.log1p()).flatten(1).mean(1)
