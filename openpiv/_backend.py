"""Engine selection shared by the numerical kernels and batch reporting."""

try:
    import openpiv_rust
except ImportError:
    openpiv_rust = None

HAS_RUST = openpiv_rust is not None


def resolve_backend(backend, available):
    """Resolve the engine for a kernel, respecting an explicit user choice."""
    if backend in ("python", "scipy"):
        return "scipy"
    if backend == "auto":
        return "rust" if available else "scipy"
    if backend != "rust":
        raise ValueError(f"Unknown backend '{backend}'. Use auto, rust, scipy or python.")
    if not available:
        raise ImportError(
            "openpiv_rust is not installed. Build with maturin to enable Rust acceleration."
        )
    return "rust"


def fft_backend(backend, available, method, default_fft=True):
    """Legacy method aliases request Rust only when the engine is automatic."""
    if backend == "auto":
        if method in ("circular_rust", "rust"):
            backend = "rust"
        elif not default_fft:
            backend = "scipy"
    return resolve_backend(backend, available)


def fused_correlation(engine, method, vectorized):
    """The fused Rust kernel also computes displacement and signal-to-noise."""
    return engine == "rust" and method in ("circular", "linear") and not vectorized
