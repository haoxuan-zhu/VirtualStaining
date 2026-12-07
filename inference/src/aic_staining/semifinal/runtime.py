"""Deterministic runtime and exact epoch-boundary recovery helpers."""
from contextlib import contextmanager
import os
from pathlib import Path
import random

import numpy as np
import torch


def configure_runtime(device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device(device)


def capture_rng(device):
    numpy_state = np.random.get_state()
    return {"torch": torch.get_rng_state(), "python": random.getstate(),
            "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
            "cuda": torch.cuda.get_rng_state_all() if torch.device(device).type == "cuda" else None}


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


@contextmanager
def preserved_rng(device):
    state = capture_rng(device)
    try:
        yield
    finally:
        restore_rng(state)


def atomic_torch_save(value, path):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    torch.save(value, pending)
    pending.replace(path)


class StepEMA:
    def __init__(self, model, decay, *, foreach=False):
        import copy
        self.model = copy.deepcopy(model).requires_grad_(False).eval()
        self.decay, self.updates = decay, 0
        self.foreach = foreach

    @torch.no_grad()
    def update(self, model):
        state = model.state_dict()
        if self.foreach:
            averages, currents = {}, {}
            for name, average in self.model.state_dict().items():
                current = state[name]
                if average.is_floating_point():
                    key = (average.device, average.dtype)
                    averages.setdefault(key, []).append(average)
                    currents.setdefault(key, []).append(current)
                else:
                    average.copy_(current)
            for key in averages:
                torch._foreach_lerp_(averages[key], currents[key], 1 - self.decay)
            self.updates += 1
            return
        for name, average in self.model.state_dict().items():
            current = state[name]
            if average.is_floating_point():
                average.lerp_(current, 1 - self.decay)
            else:
                average.copy_(current)
        self.updates += 1


def gradients_finite(model):
    """Inspect every gradient with one device-to-host synchronization."""
    checks = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
    return not checks or bool(torch.stack(checks).all().item())
