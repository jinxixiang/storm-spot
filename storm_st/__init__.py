from .predictor import STORMPredictor, __version__
from .registry import ORGANS


def list_organs() -> list[str]:
    return list(ORGANS)


__all__ = ["STORMPredictor", "list_organs", "__version__"]
