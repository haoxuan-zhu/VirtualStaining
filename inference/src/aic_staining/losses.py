from __future__ import annotations

import torch
from torch.nn import functional as F

from aic_staining.alignment import shift_with_border


def marker_weighted_mean(
    values: torch.Tensor,
    marker_weights: torch.Tensor,
) -> torch.Tensor:
    """Average NC values over samples with an explicit marker weighting."""
    if values.ndim != 2:
        raise ValueError(f"Marker-weighted mean expects NC values, got {values.shape}")
    if marker_weights.ndim != 1 or marker_weights.shape[0] != values.shape[1]:
        raise ValueError(
            "Marker weights must be a vector matching the value channels, "
            f"got {marker_weights.shape} for {values.shape}"
        )
    if not bool(torch.isfinite(marker_weights).all()) or bool((marker_weights < 0).any()):
        raise ValueError("Marker weights must be finite and non-negative")
    weight_sum = marker_weights.sum()
    if float(weight_sum) <= 0.0:
        raise ValueError("Marker weights must have a positive sum")
    normalized = marker_weights.to(dtype=values.dtype, device=values.device) / weight_sum
    return (values.mean(dim=0) * normalized).sum()


def translation_robust_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    radius: int,
    marker_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Minimum per-image MSE over integer translations on a common crop.

    The prediction is translated while the target remains in its registered
    frame.  Selecting one translation per image makes the loss tolerant to
    small paired-acquisition jitter without granting a spatially varying warp.
    A common interior crop prevents replicated borders from winning the
    translation choice.
    """
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(
            "Translation-robust MSE expects matching NCHW tensors, "
            f"got {prediction.shape} and {target.shape}"
        )
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 1:
        raise ValueError("Translation-robust radius must be a positive integer")
    if min(prediction.shape[-2:]) <= 2 * radius:
        raise ValueError("Translation-robust crop is empty for the requested radius")
    if marker_weights is not None:
        if marker_weights.ndim != 1 or marker_weights.shape[0] != prediction.shape[1]:
            raise ValueError("Translation-robust marker weights must match channels")
        weights = marker_weights.to(device=prediction.device, dtype=prediction.dtype)
        if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
            raise ValueError("Translation-robust marker weights must be finite and non-negative")
        if float(weights.sum()) <= 0.0:
            raise ValueError("Translation-robust marker weights must have a positive sum")
        weights = weights / weights.sum()
    else:
        weights = None

    target_crop = target[..., radius:-radius, radius:-radius]
    candidate_losses: list[torch.Tensor] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = shift_with_border(prediction, dy, dx)
            per_channel = (
                shifted[..., radius:-radius, radius:-radius] - target_crop
            ).square().mean(dim=(-2, -1))
            per_image = (
                (per_channel * weights.view(1, -1)).sum(dim=1)
                if weights is not None
                else per_channel.mean(dim=1)
            )
            candidate_losses.append(per_image)
    return torch.stack(candidate_losses, dim=1).min(dim=1).values.mean()


def geometric_mean_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Geometric mean of per-image MSE, monotonic with mean single-channel PSNR."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(
            "Geometric-mean MSE expects matching NCHW tensors, "
            f"got {prediction.shape} and {target.shape}"
        )
    if epsilon <= 0.0:
        raise ValueError("Geometric-mean MSE epsilon must be positive")
    per_image_mse = (prediction - target).square().mean(dim=(1, 2, 3))
    return torch.exp(torch.log(per_image_mse.clamp_min(epsilon)).mean())


def competition_proxy_loss(
    ssim: torch.Tensor,
    psnr: torch.Tensor,
    *,
    psnr_divisor: float = 50.0,
) -> torch.Tensor:
    if ssim.shape != psnr.shape or ssim.ndim != 2:
        raise ValueError(
            f"Competition proxy loss expects matching NC metrics, got {ssim.shape} and {psnr.shape}"
        )
    if psnr_divisor <= 0:
        raise ValueError("psnr_divisor must be positive")
    return 0.7 * (1.0 - ssim.mean()) - 0.3 * psnr.mean() / psnr_divisor


def binary_support_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    threshold: float,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Equal-weight BCE and soft-Dice loss for a thresholded support target."""
    if logits.shape != target.shape or logits.ndim != 4:
        raise ValueError(
            "Binary support loss expects matching NCHW tensors, "
            f"got {logits.shape} and {target.shape}"
        )
    if not 0.0 < threshold < 1.0:
        raise ValueError("Binary support threshold must be between zero and one")
    if smooth <= 0.0:
        raise ValueError("Binary support Dice smoothing must be positive")

    support = (target > threshold).to(dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, support)
    probabilities = torch.sigmoid(logits)
    dimensions = tuple(range(1, logits.ndim))
    intersection = (probabilities * support).sum(dim=dimensions)
    denominator = probabilities.sum(dim=dimensions) + support.sum(dim=dimensions)
    dice_loss = 1.0 - ((2.0 * intersection + smooth) / (denominator + smooth)).mean()
    return 0.5 * (bce + dice_loss)


def soft_exceedance_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    thresholds: tuple[float, ...],
    temperature: float = 0.05,
) -> torch.Tensor:
    """Match differentiable intensity-exceedance masks at several levels.

    The loss operates on the learned final image, rather than changing pixels
    after inference.  A sigmoid around each threshold supplies gradients near
    the decision boundary while retaining the continuous output value.
    """
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(
            "Soft exceedance loss expects matching NCHW tensors, "
            f"got {prediction.shape} and {target.shape}"
        )
    if not thresholds or tuple(sorted(thresholds)) != thresholds:
        raise ValueError("Soft exceedance thresholds must be non-empty and sorted")
    if thresholds[0] <= 0.0 or thresholds[-1] >= 1.0:
        raise ValueError("Soft exceedance thresholds must lie strictly inside (0, 1)")
    if len(set(thresholds)) != len(thresholds):
        raise ValueError("Soft exceedance thresholds must be unique")
    if not torch.isfinite(target).all():
        raise ValueError("Soft exceedance targets must be finite")
    if temperature <= 0.0 or not torch.isfinite(torch.tensor(float(temperature))):
        raise ValueError("Soft exceedance temperature must be positive and finite")

    losses = []
    for threshold in thresholds:
        logits = (prediction - float(threshold)) / float(temperature)
        exceedance = (target > float(threshold)).to(dtype=prediction.dtype)
        losses.append(F.binary_cross_entropy_with_logits(logits, exceedance))
    return torch.stack(losses).mean()


def support_intensity_decomposition_loss(
    support_logits: torch.Tensor,
    background_prediction: torch.Tensor,
    foreground_prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    threshold: float,
) -> torch.Tensor:
    """Identify a support gate and the two intensity regimes used by the output."""
    tensors = (support_logits, background_prediction, foreground_prediction, target)
    if target.ndim != 4 or any(tensor.shape != target.shape for tensor in tensors[:-1]):
        raise ValueError(
            "Support-intensity loss expects matching NCHW tensors, "
            f"got {[tuple(tensor.shape) for tensor in tensors]}"
        )
    if not 0.0 < threshold < 1.0:
        raise ValueError("Support-intensity threshold must be between zero and one")

    support = target > threshold
    support_float = support.to(dtype=support_logits.dtype)
    support_loss = F.binary_cross_entropy_with_logits(support_logits, support_float)

    background_mask = (~support).to(dtype=target.dtype)
    foreground_mask = support.to(dtype=target.dtype)
    background_error = (background_prediction - target).square()
    foreground_error = (foreground_prediction - target).square()
    background_loss = (background_error * background_mask).sum() / background_mask.sum().clamp_min(1.0)
    foreground_loss = (foreground_error * foreground_mask).sum() / foreground_mask.sum().clamp_min(1.0)
    return support_loss + 0.5 * (background_loss + foreground_loss)


def ordered_intensity_decomposition_loss(
    conditional_logits: torch.Tensor,
    component_predictions: torch.Tensor,
    target: torch.Tensor,
    *,
    thresholds: tuple[float, ...],
) -> torch.Tensor:
    """Train nested conditional gates and one bounded regressor per intensity bin."""
    if target.ndim != 4 or target.shape[1] != 1:
        raise ValueError("Ordered-intensity loss requires a single-channel NCHW target")
    if conditional_logits.shape != (
        target.shape[0],
        len(thresholds),
        target.shape[2],
        target.shape[3],
    ):
        raise ValueError(
            "Conditional logits must provide one aligned channel per threshold"
        )
    if component_predictions.shape != (
        target.shape[0],
        len(thresholds) + 1,
        target.shape[2],
        target.shape[3],
    ):
        raise ValueError(
            "Component predictions must provide one aligned channel per intensity bin"
        )
    if not thresholds or tuple(sorted(thresholds)) != thresholds:
        raise ValueError("Ordered-intensity thresholds must be non-empty and sorted")
    if thresholds[0] <= 0.0 or thresholds[-1] >= 1.0:
        raise ValueError("Ordered-intensity thresholds must lie strictly inside (0, 1)")

    gate_losses: list[torch.Tensor] = []
    at_risk = torch.ones_like(target, dtype=torch.bool)
    for index, threshold in enumerate(thresholds):
        exceeds = target > threshold
        if bool(at_risk.any()):
            gate_losses.append(
                F.binary_cross_entropy_with_logits(
                    conditional_logits[:, index : index + 1][at_risk],
                    exceeds.to(dtype=conditional_logits.dtype)[at_risk],
                )
            )
        at_risk = exceeds

    bounds = (0.0, *thresholds, 1.0)
    component_losses: list[torch.Tensor] = []
    for index, (lower, upper) in enumerate(zip(bounds[:-1], bounds[1:])):
        selected = target <= upper if index == 0 else target > lower
        if index < len(thresholds):
            selected = selected & (target <= upper)
        if bool(selected.any()):
            error = component_predictions[:, index : index + 1] - target
            component_losses.append(error.square()[selected].mean())

    gate_loss = torch.stack(gate_losses).mean()
    component_loss = torch.stack(component_losses).mean()
    return gate_loss + component_loss


def strong_positive_weighted_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    threshold: float,
    positive_weight: float,
) -> torch.Tensor:
    """MSE with normalized extra weight on target-defined strong positives."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(
            "Strong-positive weighted MSE expects matching NCHW tensors, "
            f"got {prediction.shape} and {target.shape}"
        )
    if not 0.0 < threshold < 1.0:
        raise ValueError("Strong-positive threshold must be between zero and one")
    if positive_weight < 1.0:
        raise ValueError("Strong-positive weight must be at least one")

    weights = torch.where(
        target > threshold,
        target.new_tensor(positive_weight),
        target.new_tensor(1.0),
    )
    squared_error = (prediction - target).square()
    return (weights * squared_error).sum() / weights.sum()


def cell_query_residual_loss(
    residual_render: torch.Tensor,
    base_prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    threshold: float,
    maximum_residual: float,
    missed_positive_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Supervise positive compositing residuals, emphasizing missed positives."""
    if (
        residual_render.shape != target.shape
        or base_prediction.shape != target.shape
        or target.ndim != 4
    ):
        raise ValueError(
            "Cell-query residual loss expects matching NCHW tensors"
        )
    if not 0.0 < threshold < 1.0:
        raise ValueError("Cell-query threshold must be in (0, 1)")
    if not 0.0 < maximum_residual <= 1.0:
        raise ValueError("Cell-query maximum residual must be in (0, 1]")
    if missed_positive_weight < 1.0:
        raise ValueError("Missed-positive weight must be at least one")

    detached_base = base_prediction.detach().clamp(0.0, 1.0)
    residual_target = (
        (target - detached_base)
        / (1.0 - detached_base).clamp_min(1e-4)
    ).clamp(0.0, maximum_residual)
    missed_positive = (target >= threshold) & (detached_base < threshold)
    weights = torch.where(
        missed_positive,
        target.new_tensor(missed_positive_weight),
        target.new_tensor(1.0),
    )
    squared_error = (residual_render - residual_target).square()
    loss = (weights * squared_error).sum() / weights.sum()
    return loss, residual_target


def ensemble_prediction_distillation_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    teacher_prediction: torch.Tensor,
    *,
    threshold: float = 0.25,
) -> torch.Tensor:
    """Use the ensemble teacher only below the GT threshold with uniform pixels."""
    if (
        prediction.shape != target.shape
        or teacher_prediction.shape != target.shape
        or target.ndim != 4
    ):
        raise ValueError(
            "Ensemble prediction distillation expects matching NCHW tensors, "
            f"got {prediction.shape}, {target.shape}, and {teacher_prediction.shape}"
        )
    if not 0.0 < threshold < 1.0:
        raise ValueError("Ensemble prediction distillation threshold must be in (0, 1)")

    teacher_target = teacher_prediction.detach().to(
        device=prediction.device,
        dtype=prediction.dtype,
    )
    mixed_target = torch.where(target < threshold, teacher_target, target)
    return F.mse_loss(prediction, mixed_target)


ENSEMBLE_PREDICTION_DISTILLATION_UNIFORM_MIXED_V1 = "uniform_mixed_v1"
ENSEMBLE_PREDICTION_DISTILLATION_TEACHER_BETTER_LOW_GT_V2 = (
    "teacher_better_low_gt_v2"
)


def teacher_better_low_gt_eligibility_mask(
    prediction: torch.Tensor,
    target: torch.Tensor,
    teacher_prediction: torch.Tensor,
    *,
    threshold: float = 0.25,
) -> torch.Tensor:
    """Select low-GT pixels where the detached teacher is closer than the student."""
    if (
        prediction.shape != target.shape
        or teacher_prediction.shape != target.shape
        or target.ndim != 4
    ):
        raise ValueError(
            "Teacher-better distillation expects matching NCHW tensors, "
            f"got {prediction.shape}, {target.shape}, and {teacher_prediction.shape}"
        )
    if not 0.0 < threshold < 1.0:
        raise ValueError("Teacher-better distillation threshold must be in (0, 1)")

    detached_target = target.detach().to(
        device=prediction.device,
        dtype=prediction.dtype,
    )
    detached_teacher = teacher_prediction.detach().to(
        device=prediction.device,
        dtype=prediction.dtype,
    )
    student_absolute_error = (prediction.detach() - detached_target).abs()
    teacher_absolute_error = (detached_teacher - detached_target).abs()
    return (
        (detached_target < threshold)
        & (teacher_absolute_error < student_absolute_error)
    ).detach()


def teacher_better_low_gt_ensemble_prediction_distillation_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    teacher_prediction: torch.Tensor,
    *,
    threshold: float = 0.25,
) -> torch.Tensor:
    """Distill only currently helpful low-GT pixels with an all-pixel denominator."""
    eligible = teacher_better_low_gt_eligibility_mask(
        prediction,
        target,
        teacher_prediction,
        threshold=threshold,
    )
    detached_teacher = teacher_prediction.detach().to(
        device=prediction.device,
        dtype=prediction.dtype,
    )
    squared_error = (prediction - detached_teacher).square()
    return (squared_error * eligible.to(squared_error.dtype)).sum() / prediction.numel()


def block_mean_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    block_size: int,
) -> torch.Tensor:
    """MSE between non-overlapping local means at a registered spatial scale."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(
            "Block-mean MSE expects matching NCHW tensors, "
            f"got {prediction.shape} and {target.shape}"
        )
    if block_size < 1 or block_size > min(prediction.shape[-2:]):
        raise ValueError("block_size must fit within the prediction")
    prediction_means = F.avg_pool2d(
        prediction,
        kernel_size=block_size,
        stride=block_size,
    )
    target_means = F.avg_pool2d(
        target,
        kernel_size=block_size,
        stride=block_size,
    )
    return F.mse_loss(prediction_means, target_means)


def privileged_descriptor_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    teacher_descriptors: torch.Tensor,
    *,
    teacher_weight: float,
    threshold: float,
    temperature: float,
) -> torch.Tensor:
    """Match image-level CD68 descriptors to cross-fitted privileged soft targets."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(
            "Privileged descriptor loss expects matching NCHW tensors, "
            f"got {prediction.shape} and {target.shape}"
        )
    if prediction.shape[1] != 1 or teacher_descriptors.shape != (prediction.shape[0], 2):
        raise ValueError("Privileged descriptor loss requires single-channel NCHW and N x 2 targets")
    if not 0.0 <= teacher_weight <= 1.0:
        raise ValueError("Privileged descriptor teacher weight must be in [0, 1]")
    if not 0.0 < threshold < 1.0:
        raise ValueError("Privileged descriptor threshold must be in (0, 1)")
    if temperature <= 0.0:
        raise ValueError("Privileged descriptor temperature must be positive")
    if not bool(torch.isfinite(teacher_descriptors).all()):
        raise ValueError("Privileged teacher descriptors contain non-finite values")

    dimensions = (1, 2, 3)
    prediction_descriptors = torch.stack(
        (
            prediction.mean(dim=dimensions),
            torch.sigmoid((prediction - threshold) / temperature).mean(dim=dimensions),
        ),
        dim=1,
    )
    target_descriptors = torch.stack(
        (
            target.mean(dim=dimensions),
            (target > threshold).to(dtype=target.dtype).mean(dim=dimensions),
        ),
        dim=1,
    )
    mixed_targets = target_descriptors.mul(1.0 - teacher_weight).add(
        teacher_descriptors.to(dtype=target.dtype, device=target.device),
        alpha=teacher_weight,
    )
    return F.mse_loss(prediction_descriptors, mixed_targets)


def cross_stain_patch_contrastive_loss(
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    """Align DAPI tokens with co-registered training-only stain tokens."""
    if student_features.ndim != 4 or teacher_features.ndim != 5:
        raise ValueError(
            "Cross-stain contrastive loss expects BCHW student and BMCHW teacher "
            f"features, got {student_features.shape} and {teacher_features.shape}"
        )
    batch, channels, height, width = student_features.shape
    if teacher_features.shape[0] != batch or teacher_features.shape[2:] != (
        channels,
        height,
        width,
    ):
        raise ValueError(
            "Cross-stain student and teacher feature grids must match, got "
            f"{student_features.shape} and {teacher_features.shape}"
        )
    if teacher_features.shape[1] < 1:
        raise ValueError("Cross-stain contrastive loss requires at least one teacher stain")
    if temperature <= 0.0:
        raise ValueError("Cross-stain contrastive temperature must be positive")

    student_tokens = F.normalize(
        student_features.flatten(2).transpose(1, 2).reshape(-1, channels),
        dim=-1,
    )
    labels = torch.arange(student_tokens.shape[0], device=student_tokens.device)
    losses: list[torch.Tensor] = []
    for marker_index in range(teacher_features.shape[1]):
        teacher_tokens = F.normalize(
            teacher_features[:, marker_index]
            .flatten(2)
            .transpose(1, 2)
            .reshape(-1, channels)
            .detach(),
            dim=-1,
        )
        logits = student_tokens @ teacher_tokens.transpose(0, 1)
        logits = logits / temperature
        losses.append(
            0.5
            * (
                F.cross_entropy(logits, labels)
                + F.cross_entropy(logits.transpose(0, 1), labels)
            )
        )
    return torch.stack(losses).mean()


def paired_feature_matching_loss(
    prediction_features: torch.Tensor,
    target_features: torch.Tensor,
) -> torch.Tensor:
    """Match co-registered features without treating other tissue as negatives."""
    if prediction_features.shape != target_features.shape:
        raise ValueError(
            "Paired feature matching requires equal BCHW tensors, got "
            f"{prediction_features.shape} and {target_features.shape}"
        )
    if prediction_features.ndim != 4 or prediction_features.shape[1] < 1:
        raise ValueError(
            "Paired feature matching expects BCHW tensors with feature channels"
        )
    prediction_normalized = F.normalize(prediction_features, dim=1)
    target_normalized = F.normalize(target_features.detach(), dim=1)
    return (
        (prediction_normalized - target_normalized)
        .square()
        .sum(dim=1)
        .mean()
    )


def _gaussian_downsample(images: torch.Tensor) -> torch.Tensor:
    coefficients = images.new_tensor((1.0, 4.0, 6.0, 4.0, 1.0))
    kernel = coefficients[:, None] * coefficients[None, :]
    kernel = (kernel / kernel.sum()).view(1, 1, 5, 5)
    kernel = kernel.expand(images.shape[1], 1, 5, 5)
    padded = F.pad(images, (2, 2, 2, 2), mode="reflect")
    return F.conv2d(padded, kernel, stride=2, groups=images.shape[1])


def gaussian_pyramid_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    levels: int = 3,
) -> torch.Tensor:
    """Average L1 distance over a fixed binomial Gaussian pyramid."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(
            "Gaussian pyramid L1 expects matching NCHW tensors, "
            f"got {prediction.shape} and {target.shape}"
        )
    if levels < 1:
        raise ValueError("Gaussian pyramid levels must be at least one")

    prediction_level = prediction
    target_level = target
    losses: list[torch.Tensor] = []
    for level in range(levels):
        losses.append(F.l1_loss(prediction_level, target_level))
        if level + 1 < levels:
            prediction_level = _gaussian_downsample(prediction_level)
            target_level = _gaussian_downsample(target_level)
    return torch.stack(losses).mean()
