"""Engine isolation checks that run even without a compiled extension."""

import numpy as np
import pytest

from openpiv import pyprocess, validation, windef


class UnexpectedRust:
    def __getattr__(self, name):
        pytest.fail(f"Python engine called Rust {name}")


@pytest.mark.parametrize("backend", ["python", "scipy"])
@pytest.mark.parametrize("step", ["normalization", "peak", "validation", "alias"])
def test_python_isolation(monkeypatch, backend, step):
    for module in (pyprocess, validation, windef):
        monkeypatch.setattr(module, "HAS_RUST", True)
        monkeypatch.setattr(module, "openpiv_rust", UnexpectedRust(), raising=False)
    a = np.random.default_rng(9).random((96, 96))
    if step == "normalization":
        pyprocess.extended_search_area_piv(
            a, a, 16, search_area_size=32, backend=backend, use_vectorized=True
        )
    elif step == "peak":
        pyprocess.extended_search_area_piv(a, a, 32, backend=backend)
    elif step == "alias":
        pyprocess.fft_correlate_images(
            a, a, correlation_method="circular_rust", backend=backend
        )
    else:
        settings = windef.Settings(
            backend=backend, num_iterations=1, median_normalized=True
        )
        windef.PIVProcessor(settings).process(a, a)


def test_validation_without_rust(monkeypatch):
    monkeypatch.setattr(validation, "HAS_RUST", False)
    a = np.zeros((3, 3))
    with pytest.raises(ImportError, match="openpiv_rust"):
        validation.local_norm_median_val(a, a, 0.2, 3, backend="rust")
