"""Engines the benchmark can drive. Each returns an object with generate(...) and close()."""
from __future__ import annotations


def open_engine(engine, model_path, tuning):
    if engine == 'xllamacpp':
        from modelanvil.runners.gguf_runtime import GGUFSession
        return GGUFSession(model_path, tuning=tuning)
    raise ValueError(f'Unknown benchmark engine {engine!r}.')

