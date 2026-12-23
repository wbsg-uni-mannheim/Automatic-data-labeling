"""Optional logging backends.

Upstream Sudowoodo requires mlflow and tensorboardX. Both are optional here:
if a package is missing, its calls become no-ops.
"""

try:
    import mlflow  # type: ignore
except ImportError:  # pragma: no cover - depends on environment
    class _NoMlflow:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    mlflow = _NoMlflow()

try:
    from torch.utils.tensorboard import SummaryWriter  # type: ignore
except ImportError:  # pragma: no cover - depends on environment
    class SummaryWriter:  # type: ignore
        def __init__(self, *args, **kwargs):
            pass

        def add_scalars(self, *args, **kwargs):
            pass

        def close(self):
            pass
