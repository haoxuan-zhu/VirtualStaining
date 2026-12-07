"""Native single-task evaluation on decoded output bytes; scores are local proxies."""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np
from skimage.metrics import structural_similarity

from .checkpoint import state_sha
from .contracts import MARKERS, ORGANS, ORGAN_WEIGHTS, NONBLACK_METRIC_PROFILE, inside, require, supervised_tasks, validate_manifest, validate_markers
from .image_io import check_encoded, encode_prediction, read_luminance, read_pixels
from .inference import predict_one


def image_score(prediction, target):
    require(prediction.shape == target.shape and prediction.dtype == target.dtype == np.uint8,
            "Scoring requires aligned decoded RGB uint8 images")
    ssim = float(structural_similarity(prediction, target, data_range=255, channel_axis=-1,
        win_size=11, gaussian_weights=True, sigma=1.5, use_sample_covariance=False))
    mse = float(np.square(prediction.astype(np.float64) - target.astype(np.float64)).mean())
    psnr = 100.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)
    return .7 * max(0.0, min(1.0, ssim)) + .3 * max(0.0, min(1.0, psnr / 50))


def is_all_black_target(target):
    require(target.dtype == np.uint8 and target.ndim == 3 and target.shape[-1] == 3 and target.size > 0,
            "Black exclusion requires decoded nonempty RGB uint8 GT")
    return not bool(np.any(target))


def select_markers(per_organ, settings):
    require(set(per_organ) == set(ORGANS), "Validation needs every organ")
    selected = {}
    for organ in ORGANS:
        scores = per_organ[organ]
        require(scores and all(item["count"] > 0 and item["score"] is not None for item in scores.values()),
                f"No valid validation scores for {organ}; do not redistribute organ weights")
        if settings["selection"] == "fixed":
            selected[organ] = list(settings["fixed_markers"][organ])
        else:
            selected[organ] = [max(scores, key=lambda m: (scores[m]["score"], -MARKERS.index(m)))]
        require(set(selected[organ]) <= set(scores), "Selected marker has no Val supervision")
    validate_markers(selected)
    score = sum(ORGAN_WEIGHTS[organ] * sum(per_organ[organ][m]["score"] for m in selected[organ]) /
                len(selected[organ]) for organ in ORGANS)
    return selected, score


def _score_task(prediction_cpu, row, marker, input_root, output):
    size = row['width'], row['height']
    pixels = check_encoded(encode_prediction(prediction_cpu, output), size, output['format'])
    target = read_pixels(inside(input_root, row['targets'][marker]), size)
    return (row['organ'], marker), image_score(pixels, target), is_all_black_target(target)


def evaluate(model, manifest, input_root, output, settings, device="cpu", markers=MARKERS, *, workers=1):
    require(type(workers) is int and 1 <= workers <= 16, 'Invalid scoring worker count')
    validate_manifest(manifest, "val")
    supervised_tasks(manifest, markers)
    model.eval()
    initial_state = state_sha(model)
    sums, counts = defaultdict(float), defaultdict(int)
    full_sums, totals = defaultdict(float), defaultdict(int)
    exclude_black = settings.get("metric_profile") == NONBLACK_METRIC_PROFILE
    def consume(result):
        key, score, black = result
        totals[key] += 1
        full_sums[key] += score
        if not exclude_black or not black:
            sums[key] += score
            counts[key] += 1
    # Only deterministic CPU encoding/scoring overlaps. GPU prediction remains
    # one image, one marker, seed reset per task, in the original manifest order.
    # FIFO consumption preserves floating-point summation order exactly.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for row in manifest['samples']:
            size = row['width'], row['height']
            image = read_luminance(inside(input_root, row['input']), size)
            for marker in markers:
                if marker not in row['targets']:
                    continue
                prediction = predict_one(model, image, marker, device).detach().cpu()
                if workers == 1:
                    consume(_score_task(prediction, row, marker, input_root, output))
                else:
                    pending.append(pool.submit(_score_task, prediction, row, marker, input_root, output))
                    if len(pending) >= 2 * workers:
                        consume(pending.popleft().result())
        while pending:
            consume(pending.popleft().result())
    require(state_sha(model) == initial_state, "Validation changed model parameters/buffers")
    per_organ = {organ: {marker: {"score": sums[organ, marker] / counts[organ, marker] if counts[organ, marker] else None,
                                "count": counts[organ, marker]}
                        for marker in MARKERS if totals[organ, marker]} for organ in ORGANS}
    if exclude_black:
        for organ, values in per_organ.items():
            for marker, item in values.items():
                key = organ, marker
                item.update(total=totals[key], excluded=totals[key] - counts[key],
                            full_sample_score=full_sums[key] / totals[key])
    selected, score = select_markers(per_organ, settings)
    return dict(markers=selected, score=score, per_organ=per_organ)
