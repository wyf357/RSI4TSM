"""Independent FASE paper reproduction; not the paper authors' source code."""

from .config import FASEConfig, PAPER_MODELS

__all__ = ["FASEConfig", "PAPER_MODELS", "FASEAgent"]
__version__ = "0.1.0"


def __getattr__(name):
    if name == "FASEAgent":
        from .engine import FASEAgent
        return FASEAgent
    raise AttributeError(name)
