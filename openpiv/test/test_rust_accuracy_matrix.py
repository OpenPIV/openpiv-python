"""Representative engine combinations, including the fused Rust path."""

import numpy as np
import pytest

from openpiv import pyprocess, windef

openpiv_rust = pytest.importorskip("openpiv_rust")


@pytest.mark.parametrize(
    "method,peak,snr,window,search,precision",
    [
        ("circular", "gaussian", "peak2mean", 32, 32, "f32"),
        ("circular", "parabolic", "peak2peak", (24, 32), (32, 48), "f64"),
        ("linear", "centroid", "peak2mean", 32, 32, "f64"),
        ("linear", "gaussian", "peak2peak", (32, 24), (48, 32), "f64"),
    ],
)
def test_fused_displacements(method, peak, snr, window, search, precision):
    rng = np.random.default_rng(43)
    a = (rng.random((128, 144)) < 0.08).astype(float)
    b = np.roll(a, (-2, 3), axis=(0, 1))
    options = dict(
        window_size=window,
        search_area_size=search,
        overlap=12,
        correlation_method=method,
        subpixel_method=peak,
        sig2noise_method=snr,
        precision=precision,
        use_vectorized=False,
    )
    reference = pyprocess.extended_search_area_piv(a, b, backend="scipy", **options)
    result = pyprocess.extended_search_area_piv(a, b, backend="rust", **options)
    for actual, expected in zip(result, reference, strict=True):
        tol = 1e-4 if precision == "f32" else 1e-8
        np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)
    for component, shift in zip(result[:2], [3, -2], strict=True):
        assert np.median(component) == pytest.approx(shift, abs=0.1)


@pytest.mark.parametrize("deformation", ["symmetric", "second image"])
@pytest.mark.parametrize("normalized", [True, False])
def test_masked_multipass_engines(deformation, normalized):
    a = np.random.default_rng(85).random((192, 192))
    b = np.roll(a, (2, 1), axis=(0, 1))
    mask = np.zeros_like(a, dtype=bool)
    mask[:48, :48] = True
    settings = windef.Settings(
        num_iterations=2,
        deformation_method=deformation,
        median_normalized=normalized,
        backend="scipy",
    )
    processor = windef.PIVProcessor(settings)
    reference = processor.process(a, b, mask)
    settings.backend = "rust"
    actual = processor.process(a, b, mask)
    for measured, expected in zip(actual, reference, strict=True):
        np.testing.assert_array_equal(
            np.ma.getmaskarray(measured), np.ma.getmaskarray(expected)
        )
        np.testing.assert_allclose(measured, expected, atol=1e-4, rtol=1e-4)
