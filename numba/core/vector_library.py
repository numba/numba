"""Discover runtimes that provide LLVM 22's vector-library ABI exports.

The export requirements must be reviewed when LLVM's mappings change.
"""

import ctypes
from ctypes.util import find_library
import functools
import platform
import re
import sys

from llvmlite import binding as llvm


NO_LIBRARY = 'NoLibrary'

# Map vector library names to spellings used for library discovery.
_LIBRARIES = {
    'darwin_libsystem_m': 'System',
    'accelerate': 'Accelerate',
    'svml': 'svml',
    'libmvec': 'mvec',
    'amdlibm': 'amdlibm',
    'sleefgnuabi': 'sleefgnuabi',
    'armpl': 'armpl_lp64',
}


# Map platform and architecture pairs to compatible vector math libraries. For
# 'auto', libraries are tried in order until one of them loads. Otherwise,
# NO_LIBRARY is selected. Explicitly requested libraries must also be listed
# here for the current platform.
_PLATFORM_VECTOR_LIBRARIES = {
    ('darwin', 'arm64'): ('darwin_libsystem_m', 'accelerate'),
    ('linux', 'x86_64'): ('libmvec', 'svml', 'amdlibm'),
    ('linux', 'amd64'): ('libmvec', 'svml', 'amdlibm'),
    ('linux', 'aarch64'): ('libmvec', 'sleefgnuabi', 'armpl'),
    # TODO: add support for other supported platform libraries and test.
    # ('linux', 'riscv64'): ('sleefgnuabi',),
    # ('linux', 'ppc64le'): ('massv',),
    # ('win32', 'x86_64'): ('svml',),
    # ('win32', 'amd64'): ('svml',),
}


def _candidates():
    return _PLATFORM_VECTOR_LIBRARIES.get(
        (sys.platform, platform.machine().lower()), ())


_LIBMVEC_MIN_GLIBC = {
    'x86_64': (2, 35),
    'amd64': (2, 35),
    'aarch64': (2, 40),
}


def _glibc_version():
    lib, ver = platform.libc_ver()
    if lib != 'glibc' or not ver:
        return None
    m = re.match(r'(\d+)\.(\d+)', ver)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _libmvec_symbols():
    functions = 'sin cos tan exp log'.split()
    machine = platform.machine().lower()
    if machine in ('x86_64', 'amd64'):
        symbols = []
        for name in functions:
            symbols.extend((f'_ZGVbN2v_{name}', f'_ZGVdN4v_{name}',
                            f'_ZGVbN4v_{name}f', f'_ZGVdN8v_{name}f'))
        symbols.extend(('_ZGVbN2vv_pow', '_ZGVdN4vv_pow',
                        '_ZGVbN4vv_powf', '_ZGVdN8vv_powf'))
        return tuple(symbols)
    symbols = []
    for name in functions:
        symbols.extend((f'_ZGVnN2v_{name}', f'_ZGVnN2v_{name}f',
                        f'_ZGVnN4v_{name}f'))
    symbols.extend(('_ZGVnN2vv_pow', '_ZGVnN2vv_powf', '_ZGVnN4vv_powf'))
    return tuple(symbols)


def _symbols(vector_library):
    """Return the expected LLVM vector ABI symbols for a vector_library.

    LLVM vector function mappings (VecFuncs.def):
    https://github.com/llvm/llvm-project/blob/4434dabb69916856b824f68a64b029c67175e532/llvm/include/llvm/Analysis/VecFuncs.def
    """
    if vector_library == 'svml':
        functions = 'sin cos tan pow exp exp2 log log2 log10 sqrt'.split()
        return tuple(f'__svml_{name}{suffix}' for name in functions
                     for suffix in ('2', '4', '8', 'f4', 'f8', 'f16'))
    if vector_library == 'accelerate':
        functions = ('ceil fabs floor sqrt exp expm1 log log1p log10 logb '
                     'sin cos tan asin acos atan atan2 sinh cosh tanh '
                     'asinh acosh atanh').split()
        return tuple(f'v{name}f' for name in functions)
    if vector_library == 'darwin_libsystem_m':
        functions = ('exp acos asin atan atan2 cos sin tan cbrt erf pow '
                     'sinh cosh tanh asinh acosh atanh').split()
        return tuple(f'_simd_{name}_{suffix}' for name in functions
                     for suffix in ('d2', 'f4'))
    if vector_library == 'libmvec':
        return _libmvec_symbols()
    if vector_library == 'sleefgnuabi':
        functions = 'sin cos tan exp log'.split()
        symbols = [f'_ZGVnN2v_{name}' for name in functions]
        symbols.extend(f'_ZGVnN4v_{name}f' for name in functions)
        symbols.extend(('_ZGVnN2vv_pow', '_ZGVnN4vv_powf'))
        return tuple(symbols)
    if vector_library == 'amdlibm':
        functions = 'sin cos tan exp exp2 log log2 log10 pow'.split()
        return tuple(sym for name in functions
                     for sym in (f'amd_vrd2_{name}', f'amd_vrs4_{name}f'))
    if vector_library == 'armpl':
        functions = 'sin cos tan exp log pow'.split()
        return tuple(f'armpl_v{name}q_f64' for name in functions) + tuple(
            f'armpl_v{name}q_f32' for name in functions)
    raise ValueError(f"Unknown vector library {vector_library!r}")


@functools.lru_cache(maxsize=None)
def _load(vector_library):
    """Load the runtime shared library for LLVM JIT symbol resolution."""
    if vector_library == 'libmvec':
        needed = _LIBMVEC_MIN_GLIBC.get(platform.machine().lower())
        got = _glibc_version()
        if needed is None or got is None or got < needed:
            raise RuntimeError(
                f"Vector library 'libmvec' requires glibc {needed}; "
                f"found {got}"
            )
    name = _LIBRARIES[vector_library]
    if vector_library == 'svml' and sys.platform == 'win32':
        name = 'svml_dispmd'
    path = find_library(name)
    if path is None:
        raise RuntimeError(
            f"Vector library {vector_library!r} could not be found"
        )
    try:
        library = ctypes.CDLL(path, mode=ctypes.RTLD_LOCAL)
        for symbol in _symbols(vector_library):
            getattr(library, symbol)
        llvm.load_library_permanently(path)
    except (OSError, AttributeError, RuntimeError) as exc:
        raise RuntimeError(
            f"Cannot load vector library {vector_library!r} "
            f"from {path!r}: {exc}"
        ) from exc
    return path


def resolve(requested='auto'):
    """Resolve a vector library and return its name and runtime path."""
    choices = ('auto', NO_LIBRARY, *_LIBRARIES)
    if not isinstance(requested, str) or requested not in choices:
        available = ('auto', NO_LIBRARY, *_candidates())
        raise ValueError(
            f"Invalid NUMBA_VECLIB value {requested!r}; "
            f"expected one of {available}"
        )
    if requested == NO_LIBRARY:
        return (NO_LIBRARY, None)
    candidates = _candidates()
    if requested != 'auto' and requested not in candidates:
        raise RuntimeError(
            f"Vector library {requested!r} is unsupported on "
            f"{sys.platform}/{platform.machine()}"
        )
    for vector_library in candidates if requested == 'auto' else (requested,):
        try:
            runtime = _load(vector_library)
        except RuntimeError:
            if requested == 'auto':
                continue
            raise
        return vector_library, runtime
    return (NO_LIBRARY, None)
