"""The optional numba import shared by the compiled kernels.

``available`` tells whether numba could be imported, ``nb`` is the module
(None without numba), ``prange`` is numba.prange or range, and `jit`
compiles a function with numba.njit (cached on disk) or returns it
unchanged without numba.
"""

try:
    import numba as nb
except ImportError:  # pragma: no cover - depends on the installation
    nb = None

available = nb is not None
prange = nb.prange if available else range


def jit(f=None, **options):
    """numba.njit(cache=True, **options) if numba is installed, else the
    plain function. Use as ``@jit``, ``@jit(parallel=True)`` or ``jit(f)``."""

    options.setdefault("cache", True)

    def decorate(g):
        return nb.njit(**options)(g) if available else g

    return decorate if f is None else decorate(f)
