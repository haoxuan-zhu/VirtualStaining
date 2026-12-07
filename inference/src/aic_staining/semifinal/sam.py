"""Training-only L2 SAM backward; the caller performs one AdamW/EMA update."""
import math
import torch
from .contracts import require
from .runtime import capture_rng, restore_rng


def validate_sam_model(model):
    require(not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and
                    m.track_running_stats for m in model.modules()),
            'SAM does not support persistent BatchNorm updates')


def sam_backward(model, optimizer, closure, device, rho):
    """Replay one already-augmented batch with identical stochastic masks.

    closure returns (scalar loss, detached diagnostics). Parameters and random
    state are restored even if the perturbed forward/backward fails. No optimizer
    or EMA state is changed here; only the second-pass gradients are retained.
    """
    require(math.isfinite(rho) and rho >= 0, 'Invalid SAM radius')
    before_rng = capture_rng(device)
    loss, details = closure()
    require(torch.isfinite(loss).item(), 'Non-finite SAM first loss')
    loss.backward()
    after_rng = capture_rng(device)
    parameters = [p for p in model.parameters() if p.grad is not None]
    require(bool(parameters), 'SAM needs first-pass gradients')
    norm = torch.linalg.vector_norm(torch.stack([
        torch.linalg.vector_norm(p.grad.detach(), 2) for p in parameters]), 2)
    require(torch.isfinite(norm).item(), 'Non-finite SAM first gradient norm')
    originals = [p.detach().clone() for p in parameters]
    try:
        with torch.no_grad():
            scale = rho / (norm + 1e-12)
            for p in parameters:
                p.add_(p.grad * scale)
        optimizer.zero_grad(set_to_none=True)
        restore_rng(before_rng)
        perturbed_loss, _ = closure()
        require(torch.isfinite(perturbed_loss).item(), 'Non-finite SAM second loss')
        perturbed_loss.backward()
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        raise
    finally:
        with torch.no_grad():
            torch._foreach_copy_(parameters, originals)
        restore_rng(after_rng)
    return loss.detach(), details
