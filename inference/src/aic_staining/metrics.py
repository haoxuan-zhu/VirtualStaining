from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def build_ssim_metric(variant: str = 'gaussian11') -> nn.Module:
    """Explicit opt-in for loss studies; legacy callers keep Gaussian11."""
    if variant == 'gaussian11':
        return GaussianSSIM()
    if variant == 'uniform7_sample':
        return UniformSSIM(window_size=7, use_sample_covariance=True)
    raise ValueError(f'Unsupported SSIM variant: {variant}')


class GaussianSSIM(nn.Module):
    """Per-image, per-channel SSIM with an 11x11 Gaussian window."""

    def __init__(self, window_size: int = 11, sigma: float = 1.5, data_range: float = 1.0) -> None:
        super().__init__()
        if window_size % 2 == 0:
            raise ValueError("SSIM window_size must be odd")
        coordinates = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        kernel_1d = torch.exp(-(coordinates.square()) / (2.0 * sigma**2))
        kernel_1d /= kernel_1d.sum()
        kernel_2d = torch.outer(kernel_1d, kernel_1d).view(1, 1, window_size, window_size)
        self.register_buffer("kernel", kernel_2d)
        self.c1 = (0.01 * data_range) ** 2
        self.c2 = (0.03 * data_range) ** 2

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if prediction.shape != target.shape or prediction.ndim != 4:
            raise ValueError(
                f"SSIM expects matching NCHW tensors, got {prediction.shape} and {target.shape}"
            )
        channels = prediction.shape[1]
        kernel = self.kernel.to(dtype=prediction.dtype).expand(channels, 1, -1, -1)
        mu_x = F.conv2d(prediction, kernel, groups=channels)
        mu_y = F.conv2d(target, kernel, groups=channels)
        mu_x_sq = mu_x.square()
        mu_y_sq = mu_y.square()
        mu_xy = mu_x * mu_y
        sigma_x_sq = F.conv2d(prediction.square(), kernel, groups=channels) - mu_x_sq
        sigma_y_sq = F.conv2d(target.square(), kernel, groups=channels) - mu_y_sq
        sigma_xy = F.conv2d(prediction * target, kernel, groups=channels) - mu_xy
        numerator = (2.0 * mu_xy + self.c1) * (2.0 * sigma_xy + self.c2)
        denominator = (mu_x_sq + mu_y_sq + self.c1) * (sigma_x_sq + sigma_y_sq + self.c2)
        return (numerator / denominator).mean(dim=(-2, -1))


class UniformSSIM(nn.Module):
    """Per-image SSIM using a valid uniform window.

    The defaults match the numerical choices made by
    ``skimage.metrics.structural_similarity`` when ``gaussian_weights=False``:
    a 7x7 window and sample covariance normalization.
    """

    def __init__(
        self,
        window_size: int = 7,
        data_range: float = 1.0,
        *,
        use_sample_covariance: bool = True,
    ) -> None:
        super().__init__()
        if window_size < 1 or window_size % 2 == 0:
            raise ValueError("SSIM window_size must be a positive odd integer")
        if data_range <= 0:
            raise ValueError("SSIM data_range must be positive")
        self.window_size = window_size
        self.covariance_normalization = (
            window_size**2 / (window_size**2 - 1)
            if use_sample_covariance and window_size > 1
            else 1.0
        )
        self.c1 = (0.01 * data_range) ** 2
        self.c2 = (0.03 * data_range) ** 2

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if prediction.shape != target.shape or prediction.ndim != 4:
            raise ValueError(
                f"SSIM expects matching NCHW tensors, got {prediction.shape} and {target.shape}"
            )
        if min(prediction.shape[-2:]) < self.window_size:
            raise ValueError(
                f"SSIM window_size {self.window_size} exceeds image shape {prediction.shape[-2:]}"
            )
        window = self.window_size
        mu_x = F.avg_pool2d(prediction, window, stride=1)
        mu_y = F.avg_pool2d(target, window, stride=1)
        mu_x_sq = mu_x.square()
        mu_y_sq = mu_y.square()
        mu_xy = mu_x * mu_y
        normalization = self.covariance_normalization
        sigma_x_sq = normalization * (
            F.avg_pool2d(prediction.square(), window, stride=1) - mu_x_sq
        )
        sigma_y_sq = normalization * (
            F.avg_pool2d(target.square(), window, stride=1) - mu_y_sq
        )
        sigma_xy = normalization * (
            F.avg_pool2d(prediction * target, window, stride=1) - mu_xy
        )
        numerator = (2.0 * mu_xy + self.c1) * (2.0 * sigma_xy + self.c2)
        denominator = (mu_x_sq + mu_y_sq + self.c1) * (
            sigma_x_sq + sigma_y_sq + self.c2
        )
        return (numerator / denominator).mean(dim=(-2, -1))


def per_image_psnr(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    data_range: float = 1.0,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(
            f"PSNR expects matching NCHW tensors, got {prediction.shape} and {target.shape}"
        )
    mse = (prediction - target).square().mean(dim=(-2, -1)).clamp_min(epsilon)
    return 10.0 * math.log10(data_range**2) - 10.0 * torch.log10(mse)


def competition_proxy_score(ssim: float, psnr: float, *, psnr_divisor: float) -> float:
    if psnr_divisor <= 0:
        raise ValueError("psnr_divisor must be positive")
    return 70.0 * ssim + 30.0 * psnr / psnr_divisor


class MarkerMetricAccumulator:
    def __init__(self, marker_names: list[str]) -> None:
        self.marker_names = marker_names
        self.ssim_sum = torch.zeros(len(marker_names), dtype=torch.float64)
        self.psnr_sum = torch.zeros(len(marker_names), dtype=torch.float64)
        self.count = 0

    def update(self, ssim: torch.Tensor, psnr: torch.Tensor) -> None:
        self.ssim_sum += ssim.detach().double().sum(dim=0).cpu()
        self.psnr_sum += psnr.detach().double().sum(dim=0).cpu()
        self.count += ssim.shape[0]

    def compute(self) -> dict[str, object]:
        if self.count == 0:
            raise ValueError("No metric samples were accumulated")
        ssim = self.ssim_sum / self.count
        psnr = self.psnr_sum / self.count
        return {
            "mean_ssim": float(ssim.mean()),
            "mean_psnr": float(psnr.mean()),
            "markers": {
                name: {"ssim": float(ssim[index]), "psnr": float(psnr[index])}
                for index, name in enumerate(self.marker_names)
            },
        }
