"""Unit tests for hybrid mesh-free FFT-PIV + optical flow refinement."""

import numpy as np

from openpiv.hybrid_piv import (
    horn_schunck,
    hybrid_meshfree_optical_flow,
    liu_shen,
    lucas_kanade,
    refine_with_optical_flow,
    register_optical_flow,
)


def _make_shear_pair(shape=(256, 256), seed=7):
    rng = np.random.default_rng(seed)
    h, w = shape
    px = rng.uniform(6, w - 6, size=1800)
    py = rng.uniform(6, h - 6, size=1800)
    u_p = 6.0 * np.tanh((py - h / 2.0) / 18.0)
    v_p = np.zeros_like(u_p)

    def _render(xs, ys):
        img = np.zeros(shape, dtype=np.float64)
        for x0, y0 in zip(xs, ys):
            ix, iy = int(round(x0)), int(round(y0))
            yy, xx = np.mgrid[max(0, iy - 4) : min(h, iy + 5), max(0, ix - 4) : min(w, ix + 5)]
            img[yy, xx] += 200.0 * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2.0 * 1.3 ** 2))
        return img

    return _render(px, py), _render(px + u_p, py + v_p)


def test_optical_flow_solvers_recover_subpixel_shift():
    fa, _ = _make_shear_pair()
    # Sub-pixel shift via Fourier phase shift or simple interpolation
    from scipy.ndimage import shift

    fb = shift(fa, shift=(-0.4, 0.7), order=3, mode="nearest")
    for fn in (horn_schunck, liu_shen, lucas_kanade):
        du, dv = fn(fa, fb)
        assert np.isclose(np.median(du[20:-20, 20:-20]), 0.7, atol=0.25)
        assert np.isclose(np.median(dv[20:-20, 20:-20]), -0.4, atol=0.25)


def test_hybrid_meshfree_optical_flow_and_custom_registration():
    fa, fb = _make_shear_pair()
    res = hybrid_meshfree_optical_flow(fa, fb, optical_flow="liu_shen", backend="scipy")
    assert res["u"].shape == fa.shape
    yy, _ = np.meshgrid(np.arange(fa.shape[0]), np.arange(fa.shape[1]), indexing="ij")
    u_true = 6.0 * np.tanh((yy - fa.shape[0] / 2.0) / 18.0)
    interior = np.s_[24:-24, 24:-24]
    rmse = np.sqrt(np.mean((res["u"][interior] - u_true[interior]) ** 2))
    assert rmse < 0.35

    # Custom callable registration
    register_optical_flow("zero_test", lambda a, b: (np.zeros_like(a), np.zeros_like(a)))
    res_z = hybrid_meshfree_optical_flow(fa, fb, optical_flow="zero_test", backend="scipy")
    assert np.allclose(res_z["du"], 0.0)


def test_refine_regular_grid_with_optical_flow():
    from openpiv import pyprocess

    fa, fb = _make_shear_pair()
    u_g, v_g, _ = pyprocess.extended_search_area_piv(
        fa, fb, window_size=32, overlap=16, search_area_size=32, backend="scipy"
    )
    xg, yg = pyprocess.get_coordinates(fa.shape, search_area_size=32, overlap=16)
    refined = refine_with_optical_flow(fa, fb, xg, yg, u_g, v_g, optical_flow="lucas_kanade")
    assert refined["u"].shape == fa.shape
    assert refined["u_pts"].shape == xg.shape
    yy, _ = np.meshgrid(np.arange(fa.shape[0]), np.arange(fa.shape[1]), indexing="ij")
    u_true = 6.0 * np.tanh((yy - fa.shape[0] / 2.0) / 18.0)
    interior = np.s_[24:-24, 24:-24]
    rmse_piv = np.sqrt(np.mean((refined["u_piv"][interior] - u_true[interior]) ** 2))
    rmse_opt = np.sqrt(np.mean((refined["u"][interior] - u_true[interior]) ** 2))
    assert rmse_opt < rmse_piv


def test_real_turbulent_jet_pair():
    import os
    from openpiv import tools

    data_dir = os.path.join(os.path.dirname(__file__), "..", "data", "test_jet_real")
    fa = tools.imread(os.path.join(data_dir, "jet_a.bmp")).astype(np.float64)
    fb = tools.imread(os.path.join(data_dir, "jet_b.bmp")).astype(np.float64)
    mask = np.zeros(fa.shape, dtype=bool)
    mask[990:, :] = True

    res = hybrid_meshfree_optical_flow(fa, fb, optical_flow="lucas_kanade", mask=mask, backend="scipy")
    assert res["u"].shape == fa.shape
    assert np.all(np.isnan(res["u"][mask]))
    assert np.nanmedian(res["v"][300:700, 300:700]) > 1.5
