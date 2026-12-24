"""End-to-end accuracy against known particle motion, in Cartesian pixels."""

import numpy as np
import pytest

from openpiv import windef

HEIGHT, WIDTH = 192, 224


def displacement(flow, x, y):
    """Forward displacement at particle positions, with y increasing upward."""
    dx, dy = x - WIDTH / 2, y - HEIGHT / 2
    zero = np.zeros_like(dx)
    if flow == "stationary":
        return zero, zero
    if flow == "horizontal":
        return zero + 3, zero
    if flow == "vertical":
        return zero, zero - 2
    if flow == "fractional":
        return zero + 2.35, zero - 1.75
    if flow == "shear":
        return -0.04 * dy, zero
    if flow == "rotation":
        angle = 0.025
        c, s = np.cos(angle), np.sin(angle)
        return (c - 1) * dx - s * dy, s * dx + (c - 1) * dy
    if flow == "stagnation":
        return 0.025 * dx, -0.025 * dy
    if flow == "parabolic":
        return 3 * (1 - (dy / (HEIGHT / 2)) ** 2), zero
    if flow == "vortex":
        rate = 0.05 * np.exp(-(dx**2 + dy**2) / (2 * 60**2))
        return -rate * dy, rate * dx
    raise ValueError(flow)


def render(x, y, intensity):
    """Deposit subpixel Gaussian particles without using a PIV warp or FFT."""
    col = x - 0.5
    row = HEIGHT - y - 0.5
    offsets = np.arange(-3, 4)
    i = np.rint(row).astype(int)[:, None, None] + offsets[None, :, None]
    j = np.rint(col).astype(int)[:, None, None] + offsets[None, None, :]
    distance2 = (i - row[:, None, None]) ** 2 + (j - col[:, None, None]) ** 2
    weights = intensity[:, None, None] * np.exp(-distance2 / (2 * 0.9**2))
    # Generate particles outside the camera as well, then crop to the sensor.
    image = np.zeros((HEIGHT + 40, WIDTH + 40))
    np.add.at(image, (i + 20, j + 20), weights)
    return image[20:-20, 20:-20]


def particle_pair(flow):
    rng = np.random.default_rng(391)
    x = rng.uniform(-8, WIDTH + 8, 3000)
    y = rng.uniform(-8, HEIGHT + 8, 3000)
    intensity = rng.uniform(0.5, 1, x.size)
    du, dv = displacement(flow, x, y)
    return render(x, y, intensity), render(x + du, y + dv, intensity)


@pytest.mark.parametrize("backend", ["scipy", "auto"])
@pytest.mark.parametrize("passes", [1, 2])
@pytest.mark.parametrize(
    "flow",
    [
        "stationary",
        "horizontal",
        "vertical",
        "fractional",
        "shear",
        "rotation",
        "stagnation",
        "parabolic",
        "vortex",
    ],
)
def test_analytical_displacement(flow, passes, backend):
    settings = windef.Settings(num_iterations=passes, backend=backend)
    x, y, u, v, flags = windef.PIVProcessor(settings).process(*particle_pair(flow))
    step = 32 if passes == 1 else 16
    centers = np.meshgrid(
        np.arange(step, WIDTH, step), np.arange(HEIGHT - step, 0, -step)
    )
    np.testing.assert_array_equal(x, centers[0])
    np.testing.assert_array_equal(y, centers[1])
    expected_u, expected_v = displacement(flow, *centers)
    du, dv = u - expected_u, v - expected_v
    error = np.hypot(du, dv)
    border = np.ones_like(flags, dtype=bool)
    border[1:-1, 1:-1] = False
    bias = np.hypot(du.mean(), dv.mean())
    rmse = np.sqrt(np.mean(error**2))
    p95 = np.percentile(error, 95)
    # These pixel budgets describe this clean, densely seeded experiment only.
    # Spatial gradients broaden peaks and the coarse vortex averages over 64 px.
    if flow == "stationary":
        limit = 1e-5
    elif flow in ("horizontal", "vertical", "fractional"):
        limit = 0.08 if passes == 1 else 0.03
    elif flow in ("parabolic", "vortex") and passes == 1:
        limit = 0.16 if flow == "parabolic" else 0.25
    else:
        limit = 0.12
    assert np.isfinite(error).all()
    assert rmse < limit
    assert bias < min(limit, 0.14)
    assert p95 < 2 * limit
    assert error[border].max() < 3 * limit
    assert flags.mean() < 0.02


@pytest.mark.parametrize("passes", [1, 2])
def test_saved_shear_preserves_row_positions(tmp_path, monkeypatch, passes):
    """An asymmetric marker ties the image row to its Cartesian y and saved flags."""
    a, b = particle_pair("shear")
    mask = np.zeros(a.shape, bool)
    mask[32, 64] = True
    settings = windef.Settings(
        save_path=tmp_path,
        num_iterations=passes,
        static_mask=mask,
        dt=0.25,
        scaling_factor=4,
    )
    frames = iter([a, b])
    monkeypatch.setattr(windef.tools, "imread", lambda _: next(frames))
    original = windef.validation.typical_validation

    def marked(u, v, *args, **kwargs):
        flags = original(u, v, *args, **kwargs)
        flags[-1, -1] = True
        return flags

    monkeypatch.setattr(windef.validation, "typical_validation", marked)
    run = windef.piv(settings)
    x, y, u, v, flags, excluded = np.loadtxt(run / "field_A0000.txt").T
    step = settings.windowsizes[passes - 1] // 2
    np.testing.assert_array_equal(excluded, (x == 16) & (y == 40))
    np.testing.assert_array_equal(flags, (x == (WIDTH - step) / 4) & (y == step / 4))
    valid = (excluded == 0) & (flags == 0)
    expected = displacement("shear", x * 4, y * 4)[0]
    assert np.sqrt(np.mean((u[valid] - expected[valid]) ** 2)) < 0.16
    assert np.max(np.abs(v[valid])) < 0.25


@pytest.mark.parametrize("level", [0, 255])
@pytest.mark.parametrize("vectorized", [True, False])
@pytest.mark.parametrize("backend", ["scipy", "auto"])
def test_featureless_frames_cannot_produce_a_displacement(level, vectorized, backend):
    from openpiv import pyprocess

    blank = np.full((96, 128), level, dtype=np.uint8)
    u, v, snr = pyprocess.extended_search_area_piv(
        blank, blank, 32, overlap=16, use_vectorized=vectorized, backend=backend
    )
    assert u.shape == v.shape == snr.shape == (5, 7)
    assert np.isnan(u).all() and np.isnan(v).all()


@pytest.mark.parametrize("shape", [(1, 1), (1, 2), (2, 3)])
def test_vectorized_all_invalid_returns_two_fields(shape):
    from openpiv import pyprocess

    correlation = np.zeros((np.prod(shape), 8, 8))
    for args, expected in [(shape, shape), ((), (np.prod(shape),))]:
        u, v = pyprocess.vectorized_correlation_to_displacements(correlation, *args)
        assert u.shape == v.shape == expected
        assert np.isnan(u).all() and np.isnan(v).all()


def test_grid_origin_with_unused_edge_pixels():
    """Uncentered windows start at the first pixel. y is relative to the used field."""
    a, b = particle_pair("shear")
    settings = windef.Settings(num_iterations=1)
    x, y, u, v, _ = windef.PIVProcessor(settings).process(a[:-5, :-7], b[:-5, :-7])
    np.testing.assert_array_equal(x[0], [32, 64, 96, 128, 160])
    np.testing.assert_array_equal(y[:, 0], [128, 96, 64, 32])
    # The last 27 sensor rows are unused. Relative to the original image, the
    # covered region starts 32 pixels above the original Cartesian origin.
    expected_u, _ = displacement("shear", x, y + 32)
    np.testing.assert_allclose(u, expected_u, atol=0.25)
    np.testing.assert_allclose(v, 0, atol=0.2)
    original = (x.copy(), y.copy(), u.copy(), v.copy())
    transformed = windef.transform_coordinates(x, y, u, v)
    restored = windef.transform_coordinates(*transformed)
    for result, reference in zip(restored, original, strict=True):
        np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize("backend", ["scipy", "auto"])
@pytest.mark.parametrize("condition", ["sparse", "noise", "saturation"])
def test_translation_under_adverse_imaging(backend, condition):
    rng = np.random.default_rng(75)
    density = 0.007 if condition == "sparse" else 0.08
    a = (rng.random((192, 192)) < density).astype(float)
    b = np.roll(a, (2, 3), axis=(0, 1))
    if condition == "noise":
        a += rng.normal(0, 0.2, size=a.shape)
        b += rng.normal(0, 0.2, size=b.shape)
    if condition == "saturation":
        a = np.clip(a * 500, 0, 255).astype(np.uint8)
        b = np.clip(b * 500, 0, 255).astype(np.uint8)
    settings = windef.Settings(num_iterations=1, backend=backend)
    _, _, u, v, flags = windef.PIVProcessor(settings).process(a, b)
    assert np.percentile(np.hypot(u - 3, v + 2), 95) < 0.25
    assert flags.mean() < 0.15


@pytest.mark.parametrize("backend", ["scipy", "auto"])
def test_large_translation_uses_extended_search(backend):
    from openpiv import pyprocess

    a = (np.random.default_rng(17).random((192, 192)) < 0.1).astype(float)
    b = np.roll(a, 20, axis=1)
    u, v, _ = pyprocess.extended_search_area_piv(
        a, b, window_size=16, search_area_size=64, overlap=32, backend=backend
    )
    assert np.median(u) == pytest.approx(20, abs=0.1)
    assert np.median(v) == pytest.approx(0, abs=0.1)


@pytest.mark.parametrize("backend", ["scipy", "auto"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_nonfinite_samples_are_local_to_window(backend, value):
    from openpiv import pyprocess

    a = np.random.default_rng(5).random((96, 96))
    b = np.roll(a, 2, axis=0)
    a[0, 0] = value
    with np.errstate(invalid="ignore"):
        u, v, _ = pyprocess.extended_search_area_piv(
            a, b, window_size=32, backend=backend
        )
    assert np.isnan(u[0, 0]) and np.isnan(v[0, 0])
    np.testing.assert_allclose(v.ravel()[1:], 2, atol=0.1)
