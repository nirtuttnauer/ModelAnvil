"""Does the installed GGUF engine use everything this CPU can do?

The xllamacpp wheel on PyPI is a portable build: on x86 it is compiled for AVX2 only, so
on a CPU with AVX-512 or AMX it leaves about half the decode speed unused (SmolLM2-135M
Q8_0 on a 4-core Xeon: ~80-150 tok/s with the wheel, ~200 with a build for that CPU).
``make engine-native`` rebuilds the engine from source for the machine it runs on.
"""
from __future__ import annotations

import logging
import platform
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# /proc/cpuinfo flag -> name llama.cpp's system info uses for the same instructions
_LINUX_FLAGS = {
    'avx2': 'AVX2',
    'avx_vnni': 'AVX_VNNI',
    'avx512f': 'AVX512',
    'avx512vbmi': 'AVX512_VBMI',
    'avx512_vnni': 'AVX512_VNNI',
    'avx512_bf16': 'AVX512_BF16',
    'amx_int8': 'AMX_INT8',
}
REBUILD_COMMAND = 'make engine-native'
_warned = False


def engine_features(system_info: str) -> set[str]:
    """CPU instruction sets the engine was compiled with, from llama.cpp's system info line
    (``CPU : SSE3 = 1 | AVX2 = 1 | ...``)."""
    return {name for name, on in re.findall(r'([A-Z][A-Z0-9_]*) = (\d+)', system_info) if on == '1'}


def cpu_features(cpuinfo: str) -> set[str]:
    """Instruction sets this CPU offers that matter to the engine (Linux x86 /proc/cpuinfo)."""
    for line in cpuinfo.splitlines():
        if line.startswith('flags'):
            flags = set(line.split(':', 1)[1].split())
            return {name for flag, name in _LINUX_FLAGS.items() if flag in flags}
    return set()


def report(system_info: str | None = None, cpuinfo: str | None = None) -> dict:
    """Compare the engine build with the CPU. ``missing`` lists instruction sets the CPU has
    but the engine doesn't use; ``advice`` is set when a rebuild would help."""
    if system_info is None:
        try:
            import xllamacpp
        except ImportError:
            return {'available': False, 'engine': [], 'cpu': [], 'missing': [], 'advice': None}
        system_info = xllamacpp.get_system_info()
    if cpuinfo is None:
        path = Path('/proc/cpuinfo')
        cpuinfo = path.read_text(errors='replace') if platform.system() == 'Linux' and path.exists() else ''
    engine, cpu = engine_features(system_info), cpu_features(cpuinfo)
    missing = sorted(cpu - engine)
    advice = (f'The GGUF engine was built without {", ".join(missing)}, which this CPU supports. '
              f'Run `{REBUILD_COMMAND}` to rebuild it for this machine (decode is often about 2x faster).'
              if missing else None)
    return {'available': True, 'engine': sorted(engine), 'cpu': sorted(cpu), 'missing': missing, 'advice': advice}


def warn_once() -> None:
    """Log the rebuild advice once per process, the first time a GGUF model loads."""
    global _warned
    if _warned:
        return
    _warned = True
    try:
        advice = report()['advice']
    except Exception:  # a probe must never stop a model from loading
        return
    if advice:
        logger.warning(advice)
