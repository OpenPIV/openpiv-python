"""Cross-module regressions for array and batch PIV workflows."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from openpiv import pyprocess, tools, windef


def test_default_array_multipass():
    a = np.random.default_rng(0).random((192, 192))
    x, y, u, v, flags = windef.simple_multipass(a, a)
    assert x.shape == y.shape == u.shape == v.shape == flags.shape == (11, 11)
    np.testing.assert_allclose(u, 0, atol=1e-5)
    np.testing.assert_allclose(v, 0, atol=1e-5)


@pytest.mark.parametrize("backend", ["scipy", "auto"])
def test_wide_window_on_short_image(backend):
    a = np.random.default_rng(0).random((64, 160))
    b = np.roll(a, (2, 4), axis=(0, 1))
    u, v, _ = pyprocess.extended_search_area_piv(
        a, b, window_size=(32, 96), overlap=(16, 48), backend=backend
    )
    assert u.shape == v.shape == (3, 2)
    np.testing.assert_allclose(u, 4, atol=0.02)
    np.testing.assert_allclose(v, 2, atol=0.02)


def test_mismatched_frames():
    a = np.ones((96, 96))
    with pytest.raises(ValueError, match="same shape"):
        pyprocess.extended_search_area_piv(a, a[:64], window_size=32)


def test_rectangular_centers():
    x, y = pyprocess.get_rect_coordinates((64, 160), (32, 96), (16, 48), True)
    np.testing.assert_array_equal(x[0], [56, 104])
    np.testing.assert_array_equal(y[:, 0], [16, 32, 48])


def test_search_area_must_fit_both_frames():
    a = np.ones((160, 64))
    with pytest.raises(ValueError, match="larger than the image"):
        pyprocess.extended_search_area_piv(
            a, a, window_size=32, overlap=16, search_area_size=(32, 96), backend="scipy"
        )


def test_plot_preserves_velocities():
    x, y = np.meshgrid([0, 1], [0, 1])
    u, v = np.ones_like(x), np.ones_like(y)
    fig, _ = tools.display_vector_field_from_arrays(x, y, u, v, None, x == 1)
    plt.close(fig)
    np.testing.assert_array_equal(u, 1)
    np.testing.assert_array_equal(v, 1)


@pytest.mark.parametrize("method", ["edges", "edge", "combined", "intensity"])
def test_dynamic_mask_preserves_static_exclusions(monkeypatch, method):
    image = np.zeros((32, 32), dtype=np.uint8)
    monkeypatch.setattr(tools, "imread", lambda _: image.copy())
    static = np.zeros_like(image, dtype=bool)
    static[0, 0] = True
    settings = windef.Settings(dynamic_masking_method=method, static_mask=static)
    calls = []

    def dynamic(frame, method, **kwargs):
        calls.append(method)
        mask = np.zeros_like(static)
        mask[4, 4] = True
        return frame, mask

    monkeypatch.setattr(windef.preprocess, "dynamic_masking", dynamic)
    _, _, mask = windef.prepare_images("a", "b", settings)
    assert calls == ["edges" if method == "edge" else method] * 2
    assert mask[0, 0] and mask[4, 4]
