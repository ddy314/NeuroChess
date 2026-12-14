"""NeuroChess: a Transformer chess engine with native PUCT search."""
from importlib import import_module

__all__ = [
    "ModelConfig",
    "NeuroChessModel",
    "LoopedModelConfig",
    "LoopedNeuroChessModel",
    "V4_PRESETS",
    "get_v4_preset",
    "QHeadConfig",
    "load_model",
]
__version__ = "1.0.0"


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = ('.looped_model' if name in ('LoopedModelConfig', 'LoopedNeuroChessModel', 'V4_PRESETS', 'get_v4_preset')
              else '.model')
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
