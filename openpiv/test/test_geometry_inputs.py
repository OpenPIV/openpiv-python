"""Boundary cases for window geometry and the two shortcut interfaces."""

import numpy as np
import pytest

from openpiv import piv, pyprocess, windef


@pytest.mark.parametrize("shortcut", [piv.simple_piv, piv.process_pair])
@pytest.mark.parametrize("window", [32, (32, 24)])
@pytest.mark.parametrize("backend", ["python", "auto"])
def test_implicit_search_area(shortcut, window, backend):
    a = np.random.default_rng(10).random((96, 192))[:, ::2]
    a.setflags(write=False)
    b = np.roll(a, 2, axis=1)
    options = dict(
        window_size=window,
        overlap=12,
        dt=0.5,
        backend=backend,
        plot=False,
        validation_method=None,
    )
    actual = shortcut(a, b, search_area_size=None, **options)
    expected = shortcut(a.copy(), b, search_area_size=window, **options)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_allclose(got, want)
    assert np.ma.median(actual[2]) == pytest.approx(4, abs=0.1)


@pytest.mark.parametrize("integer", [np.int32, np.int64, np.uint32])
def test_integer_geometry_roundtrip(integer, tmp_path):
    settings = windef.Settings(
        windowsizes=(integer(32), (integer(16), integer(24))),
        overlap=(integer(16), (integer(8), integer(12))),
        num_iterations=integer(2),
    )
    assert type(settings.windowsizes[0]) is int
    assert type(settings.overlap[1][0]) is int
    assert type(settings.num_iterations) is int
    settings.overlap = (integer(16), (integer(8), integer(12)))
    path = tmp_path / "inputs.yaml"
    settings.to_yaml(path)
    restored = windef.Settings.from_yaml(path)
    assert settings == restored
    a = np.random.default_rng(9).random((128, 128))
    field = windef.PIVProcessor(settings).process(a, a)
    reference = windef.PIVProcessor(restored).process(a, a)
    for result, expected in zip(field, reference, strict=True):
        np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("bad", [True, np.bool_(True), 4.5, np.float64(4.0)])
def test_nonintegers_do_not_pass_geometry_validation(bad):
    with pytest.raises(ValueError):
        windef.Settings(overlap=(bad, 16, 8))


@pytest.mark.parametrize("backend", ["scipy", "auto"])
@pytest.mark.parametrize("size", [31, 32])
def test_window_exactly_matches_image(size, backend):
    a = np.random.default_rng(11).random((size, size))
    b = np.roll(a, (2, -3), axis=(0, 1))
    u, v, _ = pyprocess.extended_search_area_piv(
        a, b, window_size=size, backend=backend
    )
    assert u.shape == v.shape == (1, 1)
    np.testing.assert_allclose([u.item(), v.item()], [-3, 2], atol=0.05)


@pytest.mark.parametrize("backend", ["scipy", "auto"])
def test_odd_circular_correlation_matches_direct_sum(backend):
    a = np.random.default_rng(14).random((1, 8, 11))
    b = np.roll(a, (1, 2), axis=(-2, -1))
    result = pyprocess.fft_correlate_images(
        a, b, backend=backend, normalized_correlation=False
    )
    expected = [
        [(np.roll(a, (i, j), axis=(-2, -1)) * b).sum() for j in range(-5, 6)]
        for i in range(-4, 4)
    ]
    np.testing.assert_allclose(result, [expected], atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("method", ["centroid", "gaussian", "parabolic"])
def test_subpixel_estimation_preserves_correlation_for_signal_to_noise(method):
    corr = np.ones((9, 9))
    corr[4, 4] = 10
    corr.setflags(write=False)
    peak = pyprocess.find_subpixel_peak_position(
        corr, subpixel_method=method, backend="python"
    )
    np.testing.assert_allclose(peak, (4, 4))
