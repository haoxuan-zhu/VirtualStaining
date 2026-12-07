from __future__ import annotations

import io
import random
import numpy as np
from PIL import Image

from .contracts import SEED, require, validate_output


def seed_task(device="cpu"):
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.device(device).type == "cuda":
        torch.cuda.manual_seed_all(SEED)


def read_pixels(path, size, mode="RGB"):
    with Image.open(path) as image:
        require(image.mode in ("L", "RGB") and getattr(image, "n_frames", 1) == 1 and "transparency" not in image.info,
                f"Expected single-frame 8-bit L/RGB input: {path}")
        require(image.size == tuple(size), f"Native size does not match manifest: {path}")
        require(image.getexif().get(274, 1) == 1, "EXIF rotation is not applied; require canonical official pixels")
        require(image.format in ("PNG", "JPEG"), "Only explicitly supported PNG/JPEG inputs are accepted")
        image.load()
        return np.asarray(image.convert(mode), dtype=np.uint8).copy()


def read_rgb(path, size):
    import torch
    return torch.from_numpy(read_pixels(path, size)).permute(2, 0, 1).float().div_(255)


def read_luminance(path, size):
    import torch
    return torch.from_numpy(read_pixels(path, size, "L")).unsqueeze(0).float().div_(255)


def encode_prediction(prediction, output):
    import torch
    validate_output(output)
    require(prediction.ndim == 4 and prediction.shape[0] == 1 and prediction.shape[1] in (1, 3),
            "Only one target image can be saved")
    require(torch.isfinite(prediction).all().item(), "Non-finite prediction")
    # The only post-forward operations: legal range restriction, fixed uint8 conversion, encoding.
    array = prediction[0].detach().float().clamp(0, 1).mul(255).round().to(torch.uint8)
    if array.shape[0] == 1:
        array = array.expand(3, -1, -1)
    array = array.permute(1, 2, 0).cpu().numpy()
    buffer = io.BytesIO()
    image = Image.fromarray(array)
    if output["format"] == "png":
        image.save(buffer, format="PNG", compress_level=6)
    else:
        image.save(buffer, format="JPEG", quality=output["jpeg_quality"], subsampling=0, optimize=False)
    return buffer.getvalue()


def check_encoded(raw, size, extension):
    with Image.open(io.BytesIO(raw)) as image:
        require(image.mode == "RGB" and getattr(image, "n_frames", 1) == 1 and "transparency" not in image.info,
                "Output must be single-frame 8-bit RGB without transparency")
        require(image.size == tuple(size), "Output size differs from official manifest")
        require(image.format == ("PNG" if extension == "png" else "JPEG"), "File extension/encoding mismatch")
        if image.format == "PNG":
            require(raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[24:26] == bytes((8, 2)), "PNG must be 8-bit truecolor")
        else:
            require(image.bits == 8, "JPEG must be 8-bit")
        image.load()
        array = np.asarray(image)
        require(array.dtype == np.uint8 and array.shape == (size[1], size[0], 3), "Invalid decoded pixels")
        return array.copy()
