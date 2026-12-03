"""Unit tests for density-adaptive mesh-free FFT-PIV."""

import numpy as np

from openpiv.meshfree_piv import (
    detect_particles,
    interpolate_to_grid,
    knn_median_validation,
    place_adaptive_seeds,
    meshfree_fft_piv,
    meshfree_multipass_piv,
)


def _make_uniform_shift_pair(dx: float = 3.2, dy: float = -1.7, shape=(256, 256), seed=0):
    rng = np.random.default_rng(seed)
    h, w = shape
    px = rng.uniform(6, w - 6, size=1400)
    py = rng.uniform(6, h - 6, size=1400)

    def _render(xs, ys):
        img = np.zeros(shape, dtype=np.float64)
        for x0, y0 in zip(xs, ys):
            ix, iy = int(round(x0)), int(round(y0))
            yy, xx = np.mgrid[max(0, iy - 4) : min(h, iy + 5), max(0, ix - 4) : min(w, ix + 5)]
            img[yy, xx] += 200.0 * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2.0 * 1.3 ** 2))
        return img

    return _render(px, py), _render(px + dx, py + dy)


def test_detect_and_seed_respects_mask():
    fa, _ = _make_uniform_shift_pair()
    mask = np.zeros(fa.shape, dtype=bool)
    mask[96:160, 96:160] = True
    pts = detect_particles(fa, mask=mask)
    assert len(pts) > 100
    assert not np.any(mask[pts[:, 0].astype(int), pts[:, 1].astype(int)])

    centers, wins, _ = place_adaptive_seeds(pts, fa.shape, target_particles=8, mask=mask)
    assert len(centers) > 10
    assert np.all(np.isin(wins, (16, 24, 32, 48, 64)))
    assert not np.any(mask[np.rint(centers[:, 0]).astype(int), np.rint(centers[:, 1]).astype(int)])


def test_meshfree_fft_piv_uniform_shift():
    fa, fb = _make_uniform_shift_pair(dx=3.2, dy=-1.7)
    res = meshfree_fft_piv(fa, fb, target_particles=10, backend="scipy")
    valid = ~res["invalid"]
    assert valid.mean() > 0.9
    assert np.isclose(np.median(res["u"][valid]), 3.2, atol=0.25)
    assert np.isclose(np.median(res["v"][valid]), -1.7, atol=0.25)


def test_meshfree_multipass_and_grid_projection():
    fa, fb = _make_uniform_shift_pair(dx=4.5, dy=2.3)
    res = meshfree_multipass_piv(fa, fb, backend="scipy")
    valid = ~res["invalid"]
    assert valid.mean() > 0.9
    assert np.isclose(np.median(res["u"][valid]), 4.5, atol=0.25)
    assert np.isclose(np.median(res["v"][valid]), 2.3, atol=0.25)

    gy, gx = np.meshgrid(np.linspace(32, 224, 16), np.linspace(32, 224, 16), indexing="ij")
    ug, vg = interpolate_to_grid(
        res["x"][valid], res["y"][valid], res["u"][valid], res["v"][valid], gx, gy
    )
    assert np.allclose(ug, 4.5, atol=0.3)
    assert np.allclose(vg, 2.3, atol=0.3)


def test_knn_median_validation_flags_outlier():
    x = np.linspace(0, 100, 25)
    y = np.zeros_like(x)
    u = np.ones_like(x) * 2.0
    v = np.zeros_like(x)
    u[12] = 25.0  # clear outlier
    inv = knn_median_validation(x, y, u, v, k=6)
    assert inv[12]
    assert inv.sum() == 1


def test_masked_glare_does_not_suppress_particle_detection():
    fa, _ = _make_uniform_shift_pair()
    mask = np.zeros(fa.shape, dtype=bool)
    mask[96:160, 96:160] = True
    fa[mask] = 1e6  # extreme glare inside masked region
    pts = detect_particles(fa, mask=mask)
    assert len(pts) > 100
    assert not np.any(mask[pts[:, 0].astype(int), pts[:, 1].astype(int)])


def test_schedule_mismatch_and_sparse_edge_cases():
    fa, fb = _make_uniform_shift_pair()
    try:
        meshfree_multipass_piv(fa, fb, target_particles_schedule=(16, 8), buckets_schedule=((32,),))
        assert False, "Expected ValueError for mismatched schedule lengths"
    except ValueError:
        pass

    inv_small = knn_median_validation(np.array([0.0, 1.0]), np.array([0.0, 0.0]), np.array([1.0, np.nan]), np.array([0.0, 0.0]))
    assert np.array_equal(inv_small, np.array([False, True]))

    gy, gx = np.meshgrid(np.linspace(0, 10, 4), np.linspace(0, 10, 4), indexing="ij")
    ug, vg = interpolate_to_grid(
        np.array([0.0, 5.0]), np.array([0.0, 0.0]), np.array([2.0, 2.0]), np.array([1.0, 1.0]), gx, gy
    )
    assert np.allclose(ug, 2.0) and np.allclose(vg, 1.0)
