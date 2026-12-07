from __future__ import annotations

import hashlib
from pathlib import Path
import torch

from .contracts import SEED, STAGE, require, validate_model
from .model import SingleImageMarkerNet


def state_sha(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        tensor = tensor.detach().cpu().contiguous()
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def save_checkpoint(path, model, config, provenance, training_steps):
    require(type(training_steps) is int and training_steps > 0, "A final checkpoint must have actual training updates")
    validate_model(config)
    payload = dict(stage=STAGE, seed=SEED, model=config,
                   model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                   provenance=provenance, training_steps=training_steps)
    path = Path(path)
    require(not path.exists(), "Refusing to overwrite an existing checkpoint")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(payload, dict) and set(payload) == {"stage", "seed", "model", "model_state", "provenance", "training_steps"},
            "Expected a semifinal-only checkpoint; legacy/ensemble checkpoints are not accepted")
    require(payload["stage"] == STAGE and type(payload["seed"]) is int and payload["seed"] == SEED,
            "Checkpoint stage/seed mismatch")
    require(type(payload["training_steps"]) is int and payload["training_steps"] > 0 and
            isinstance(payload["provenance"], dict) and payload["provenance"], "Missing training provenance")
    model = SingleImageMarkerNet(payload["model"])
    normalization = {name: tensor.clone() for name, tensor in model.state_dict().items()
                     if name in ("input_mean", "input_std")}
    model.load_state_dict(payload["model_state"], strict=True)
    require(all(torch.equal(model.state_dict()[name], expected) for name, expected in normalization.items()),
            "Checkpoint input normalization differs from its declared pixel-range constants")
    require(all(torch.isfinite(t).all().item() for t in model.state_dict().values()), "Non-finite checkpoint state")
    model.requires_grad_(False).eval().to(device)
    return model, {key: value for key, value in payload.items() if key != "model_state"}
