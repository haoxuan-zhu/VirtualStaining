from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch.nn import functional as F


def parse_integer_translation(value: Any, *, name: str) -> tuple[int, int]:
    if value is None:
        return (0, 0)
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
    ):
        raise ValueError(f"{name} must contain exactly two integers [dy, dx]")
    return int(value[0]), int(value[1])


def configured_output_translation(config: Mapping[str, Any]) -> tuple[int, int]:
    experiment = config.get("experiment", {})
    if not isinstance(experiment, Mapping):
        raise TypeError("experiment must be a mapping")
    return parse_integer_translation(
        experiment.get("output_translation"),
        name="experiment.output_translation",
    )


def configured_training_target_translation(
    config: Mapping[str, Any],
) -> tuple[int, int]:
    data = config.get("data", {})
    if not isinstance(data, Mapping):
        raise TypeError("data must be a mapping")
    return parse_integer_translation(
        data.get("training_target_translation"),
        name="data.training_target_translation",
    )


def shift_with_border(images: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Return output[y, x] = input[y + dy, x + dx] with replicated borders."""
    if images.ndim not in (3, 4):
        raise ValueError("Expected a CHW or NCHW tensor")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (dy, dx)):
        raise TypeError("dy and dx must be integers")
    height, width = images.shape[-2:]
    if abs(dy) >= height or abs(dx) >= width:
        raise ValueError("Translation must be smaller than the image")
    if dy == 0 and dx == 0:
        return images
    y0, y1 = max(dy, 0), height + min(dy, 0)
    x0, x1 = max(dx, 0), width + min(dx, 0)
    core = images[..., y0:y1, x0:x1]
    return F.pad(
        core,
        (max(-dx, 0), max(dx, 0), max(-dy, 0), max(dy, 0)),
        mode="replicate",
    )
