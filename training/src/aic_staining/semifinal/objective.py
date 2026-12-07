"""The original pixel/SSIM, coarse and support-intensity losses."""
import torch
from collections import Counter
from torch.nn import functional as F
from aic_staining.losses import support_intensity_decomposition_loss
from aic_staining.pixel_objective import primary_pixel_error
from .contracts import ORGANS, require


def organ_loss_scales(manifest, markers, weights):
    """Only Train task counts set weights; every task remains in each epoch."""
    if weights is None:
        return None
    counts = Counter(row["organ"] for row in manifest["samples"]
                     for marker in markers if marker in row["targets"])
    require(set(counts) == set(ORGANS) == set(weights), "Organ weighting needs all Train organs")
    total = sum(counts.values())
    return {organ: weights[organ] * total / counts[organ] for organ in ORGANS}


def training_loss(outputs, target, marker, settings, metric, threshold, sample_weights=None):
    if "score_objective" in settings:
        from .score_objective import score_training_loss
        return score_training_loss(outputs, target, marker, settings, metric, threshold, sample_weights)
    prediction = outputs["prediction"].float()
    objective = settings["pixel_objective"]
    delta = objective["delta"] if objective["name"] == "mse_matched_huber" else None
    pixel_error = primary_pixel_error(prediction, target, delta)
    if objective["name"] == "intensity_weighted_mse":
        # Targets stay unchanged. Normalize spatial loss weights per image so
        # the existing Train organ weighting and tail-batch scale are retained.
        spatial = 1 + objective["strength"] * target.detach().float()
        spatial = spatial / spatial.mean(dim=(1, 2, 3), keepdim=True)
        pixel_error = pixel_error * spatial
    coarse_target = F.adaptive_avg_pool2d(target, outputs["coarse"].shape[-2:])
    if sample_weights is None:
        pixel = pixel_error.mean()
        structural = 1 - metric(prediction, target).mean()
        coarse = F.mse_loss(outputs["coarse"].float(), coarse_target)
    else:
        weights = torch.as_tensor(sample_weights, device=target.device, dtype=torch.float32)
        require(weights.shape == (len(target),) and torch.isfinite(weights).all().item() and
                (weights > 0).all().item(), "One finite positive training weight per image is required")
        # Divide by batch size, never by this batch's sum of weights: the Train
        # population normalization must survive mixed-organ and tail batches.
        def average(values):
            return (values.flatten(1).mean(1) * weights).mean()
        pixel = average(pixel_error)
        structural = average(1 - metric(prediction, target))
        coarse = average((outputs["coarse"].float() - coarse_target).square())
    decomposition = support_intensity_decomposition_loss(outputs["support_logits"].float(),
        outputs["background"].float(), outputs["foreground"].float(), target, threshold=threshold)
    weight = settings["ssim_weight"]
    loss = (1 - weight) * pixel + weight * structural
    loss = loss + settings["coarse_auxiliary_weight"] * coarse
    loss = loss + settings["support_intensity_decomposition_weight"] * decomposition
    # Equal task sampling makes mean-normalized weights preserve the original objective scale.
    weights = settings["marker_weights"]
    loss = loss * weights[marker] * len(weights) / sum(weights.values())
    values = torch.stack([v.detach() for v in (pixel, structural, coarse, decomposition)]).tolist()
    return loss, dict(zip(("pixel", "ssim_loss", "coarse", "decomposition"), values))
