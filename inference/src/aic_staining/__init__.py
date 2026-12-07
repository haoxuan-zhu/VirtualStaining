"""AIC virtual staining training and inference components."""

__all__ = ["CompactUNet"]


def __getattr__(name):
    # Inspection/packaging commands must not import the training stack.
    if name == "CompactUNet":
        from .model import CompactUNet
        return CompactUNet
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

