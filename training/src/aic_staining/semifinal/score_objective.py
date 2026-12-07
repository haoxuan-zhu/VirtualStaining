"""Train-only continuous surrogate of the per-image clipped SSIM/PSNR score.

Native evaluation uses encoded RGB uint8 pixels. Training never changes the
target or excludes black examples. RGB8 prediction loss is an explicit opt-in.
"""
import torch
from torch.nn import functional as F
from aic_staining.losses import support_intensity_decomposition_loss
from .contracts import require


def fixed_rgb8_ste(prediction):
    """Train-only fixed PNG8 forward values, clipped-identity surrogate gradient.

    This is not the true derivative of rounding. No learned thresholds, image
    adjustments or inference operations are introduced.
    """
    bounded = prediction.float().clamp(0, 1)
    quantized = bounded.mul(255).round().div(255)
    return quantized.detach() + (bounded - bounded.detach())


def per_image_score_terms(prediction, target, channel_ssim):
    """Average RGB MSE before log and channel SSIM before clipping, per image."""
    require(prediction.shape == target.shape and prediction.ndim == 4, "Aligned NCHW images required")
    require(channel_ssim.ndim == 2 and channel_ssim.shape[0] == len(prediction), "Per-image/channel SSIM required")
    mse = (prediction.float() - target.float()).square().flatten(1).mean(1)
    # Normalized pixels: PSNR/50 = -log10(MSE)/5. The 1e-5 floor
    # corresponds exactly to the score's 50 dB cap and avoids log(0).
    psnr50_loss = 1 + torch.log10(mse.clamp(1e-5, 1.0)) / 5
    structural_loss = 1 - channel_ssim.float().mean(1).clamp(0, 1)
    return mse, structural_loss, psnr50_loss


def per_image_decomposition(outputs, target, threshold):
    """Normalize each image's support regimes before population weighting.

    Empty foreground/background regimes contribute zero for that image. The
    target is used only to form the same Train-only auxiliary masks as before.
    """
    require(target.ndim == 4 and 0 < threshold < 1, "Aligned NCHW target and valid threshold required")
    logits, background, foreground = (outputs[k].float() for k in
                                      ("support_logits", "background", "foreground"))
    require(all(x.shape == target.shape for x in (logits, background, foreground)),
            "Auxiliary predictions must match target")
    positive = (target > threshold).to(target.dtype)
    negative = 1 - positive
    support = F.binary_cross_entropy_with_logits(logits, positive, reduction="none").flatten(1).mean(1)
    def masked_error(prediction, mask):
        return ((prediction - target).square() * mask).flatten(1).sum(1) / mask.flatten(1).sum(1).clamp_min(1)
    return support + .5 * (masked_error(background, negative) + masked_error(foreground, positive))


def score_training_loss(outputs, target, marker, settings, metric, threshold, sample_weights=None):
    prediction = outputs["prediction"].float()
    quantization = settings["score_objective"].get("prediction_quantization")
    require(quantization in (None, "fixed_rgb8_ste_v1"), "Unregistered prediction quantization")
    score_prediction = fixed_rgb8_ste(prediction) if quantization else prediction
    channel_ssim = metric(score_prediction, target)
    pixel, structural, psnr50 = per_image_score_terms(score_prediction, target, channel_ssim)
    if sample_weights is None:
        weights = torch.ones_like(pixel)
    else:
        weights = torch.as_tensor(sample_weights, device=target.device, dtype=torch.float32)
        require(weights.shape == pixel.shape and torch.isfinite(weights).all().item() and
                (weights > 0).all().item(), "One finite positive training weight per image is required")
    average = lambda values: (values * weights).mean()
    coarse_target = F.adaptive_avg_pool2d(target, outputs["coarse"].shape[-2:])
    coarse = average((outputs["coarse"].float() - coarse_target).square().flatten(1).mean(1))
    if settings.get("decomposition_reduction") == "per_image_organ_weighted":
        require(sample_weights is not None, "Declared organ weights required for per-image decomposition")
        decomposition = average(per_image_decomposition(outputs, target, threshold))
    else:
        # Keep every previously registered recipe's loss and gradients intact.
        decomposition = support_intensity_decomposition_loss(outputs["support_logits"].float(),
            outputs["background"].float(), outputs["foreground"].float(), target, threshold=threshold)
    primary = settings["score_objective"]["scale"] * average(.7 * structural + .3 * psnr50)
    if "mse_ssim_mix" in settings["score_objective"]:
        # Mix the two existing primary objectives only. Auxiliary terms retain
        # their original scale and are added exactly once below.
        mix = settings["score_objective"]["mse_ssim_mix"]
        ssim_weight = .7 * settings["score_objective"]["scale"]
        legacy = average((1 - ssim_weight) * pixel +
                         ssim_weight * (1 - channel_ssim.float().mean(1)))
        primary = (1 - mix) * primary + mix * legacy
    loss = primary + settings["coarse_auxiliary_weight"] * coarse
    loss = loss + settings["support_intensity_decomposition_weight"] * decomposition
    frequency = None
    if "frequency_auxiliary" in settings:
        from .frequency_objective import log_focal_frequency_per_image
        frequency = average(log_focal_frequency_per_image(prediction, target))
        loss = loss + settings["frequency_auxiliary"]["weight"] * frequency
    regional = None
    if "regional_auxiliary" in settings:
        from .regional_objective import block_mean_mse_per_image
        regional = average(block_mean_mse_per_image(prediction, target))
        loss = loss + settings["regional_auxiliary"]["weight"] * regional
    marker_weights = settings["marker_weights"]
    loss = loss * marker_weights[marker] * len(marker_weights) / sum(marker_weights.values())
    terms = (average(pixel), average(structural), coarse, decomposition, average(psnr50))
    names = ("pixel", "ssim_loss", "coarse", "decomposition", "psnr50_loss")
    if quantization:
        terms += ((prediction - score_prediction).abs().mean(),)
        names += ("quantization_mae",)
    values = torch.stack([v.detach() for v in terms]).tolist()
    detail = dict(zip(names, values))
    if frequency is not None:
        detail["frequency"] = float(frequency.detach())
    if regional is not None:
        detail["regional"] = float(regional.detach())
    return loss, detail
