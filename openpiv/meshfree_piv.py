"""Density-adaptive mesh-free FFT-PIV prototype."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.spatial import cKDTree

from openpiv import pyprocess


def detect_particles(
    frame: np.ndarray,
    sigma: float = 1.0,
    threshold_rel: float = 0.25,
    min_distance: int = 3,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Detect particle centers (row, col) via smoothed local maxima."""
    img = np.asarray(frame, dtype=np.float64)
    if mask is not None:
        mask_bool = np.asarray(mask, dtype=bool)
        img = np.where(mask_bool, 0.0, img)
    else:
        mask_bool = None
    smooth = gaussian_filter(img, sigma=sigma)
    valid_vals = smooth[~mask_bool] if mask_bool is not None and np.any(~mask_bool) else smooth
    bg = np.median(valid_vals)
    peak_thresh = bg + threshold_rel * max(valid_vals.max() - bg, 1e-12)
    local_max = smooth == maximum_filter(smooth, size=2 * min_distance + 1)
    hits = local_max & (smooth > peak_thresh)
    if mask_bool is not None:
        hits &= ~mask_bool
    rows, cols = np.nonzero(hits)
    return np.column_stack((rows, cols)).astype(np.float64)


def place_adaptive_seeds(
    particles_yx: np.ndarray,
    image_shape: Tuple[int, int],
    target_particles: int = 10,
    buckets: Sequence[int] = (16, 24, 32, 48, 64),
    overlap_factor: float = 0.5,
    mask: np.ndarray | None = None,
    flow_scale: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place density-adaptive interrogation centers guaranteeing >= target_particles.

    Returns
    -------
    centers_yx : (M, 2) float64 array of (row, col) interrogation centers.
    win_sizes : (M,) int32 array of bucketed window sizes.
    radii : (M,) float64 array of local k-NN radii R_k.
    """
    h, w = image_shape
    buckets_arr = np.asarray(sorted(buckets), dtype=np.int32)
    min_win, max_win = int(buckets_arr[0]), int(buckets_arr[-1])

    if mask is not None and len(particles_yx) > 0:
        mask_bool = np.asarray(mask, dtype=bool)
        py_i = np.clip(np.rint(particles_yx[:, 0]).astype(np.int64), 0, h - 1)
        px_i = np.clip(np.rint(particles_yx[:, 1]).astype(np.int64), 0, w - 1)
        particles_yx = particles_yx[~mask_bool[py_i, px_i]]

    if len(particles_yx) < target_particles:
        raise ValueError(
            f"Need at least {target_particles} detected particles, got {len(particles_yx)}."
        )

    tree = cKDTree(particles_yx)
    step = max(4, min_win // 2)
    margin = min_win // 2
    ys = np.arange(margin, h - margin, step, dtype=np.float64)
    xs = np.arange(margin, w - margin, step, dtype=np.float64)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    candidates = np.column_stack((gy.ravel(), gx.ravel()))

    if mask is not None:
        mask_bool = np.asarray(mask, dtype=bool)
        cy_i = np.rint(candidates[:, 0]).astype(np.int64)
        cx_i = np.rint(candidates[:, 1]).astype(np.int64)
        candidates = candidates[~mask_bool[cy_i, cx_i]]

    dists, _ = tree.query(candidates, k=target_particles)
    r_k = dists[:, -1]

    # Required square window size to enclose R_k (diameter ~ 2 * R_k), snapped to buckets
    desired = np.clip(2.0 * r_k, min_win, max_win)
    idx = np.searchsorted(buckets_arr, desired, side="left")
    idx = np.clip(idx, 0, len(buckets_arr) - 1)
    cand_wins = buckets_arr[idx]

    half = cand_wins / 2.0
    in_bounds = (
        (candidates[:, 0] - half >= 0)
        & (candidates[:, 0] + half <= h)
        & (candidates[:, 1] - half >= 0)
        & (candidates[:, 1] + half <= w)
        & (2.0 * r_k <= max_win * 1.05)
    )
    candidates = candidates[in_bounds]
    cand_wins = cand_wins[in_bounds]
    r_k = r_k[in_bounds]

    # Combine seeding-density scale with optional flow-feature spacing multiplier (Yu & Xu 2016)
    if flow_scale is not None:
        cy_i = np.clip(np.rint(candidates[:, 0]).astype(np.int64), 0, h - 1)
        cx_i = np.clip(np.rint(candidates[:, 1]).astype(np.int64), 0, w - 1)
        cand_scale = flow_scale[cy_i, cx_i]
    else:
        cand_scale = np.ones(len(candidates), dtype=np.float64)

    # Process smallest (highest-resolution) candidates first with radius-aware thinning
    order = np.argsort(r_k * cand_scale, kind="mergesort")
    selected_idx = np.empty(len(order), dtype=np.int64)
    selected_pts = np.empty((len(order), 2), dtype=np.float64)
    n_sel = 0

    for i in order:
        pt = candidates[i]
        min_sep2 = (overlap_factor * float(cand_wins[i]) * float(cand_scale[i])) ** 2
        if n_sel == 0:
            selected_idx[n_sel] = i
            selected_pts[n_sel] = pt
            n_sel += 1
            continue
        dy = selected_pts[:n_sel, 0] - pt[0]
        dx = selected_pts[:n_sel, 1] - pt[1]
        if np.all(dx * dx + dy * dy >= min_sep2):
            selected_idx[n_sel] = i
            selected_pts[n_sel] = pt
            n_sel += 1

    sel = selected_idx[:n_sel]
    return candidates[sel], cand_wins[sel], r_k[sel]


def _gaussian_apodization(win_size: int, sigma_frac: float = 0.35) -> np.ndarray:
    """Smooth isotropic window weights to suppress rectangular corner artifacts."""
    coords = np.arange(win_size, dtype=np.float64) - (win_size - 1) / 2.0
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    sigma = sigma_frac * win_size
    return np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))


def _extract_bucket_windows(
    frame: np.ndarray,
    centers_yx: np.ndarray,
    win_size: int,
    apod_kernel: np.ndarray | None,
) -> np.ndarray:
    """Extract (N, win_size, win_size) sub-windows around integer-snapped centers."""
    half = win_size // 2
    n = len(centers_yx)
    out = np.empty((n, win_size, win_size), dtype=np.float64)
    rows = np.rint(centers_yx[:, 0]).astype(np.int64) - half
    cols = np.rint(centers_yx[:, 1]).astype(np.int64) - half
    for k in range(n):
        r0, c0 = rows[k], cols[k]
        out[k] = frame[r0 : r0 + win_size, c0 : c0 + win_size]
    if apod_kernel is not None:
        out *= apod_kernel[None, :, :]
    return out


def knn_median_validation(
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    k: int = 8,
    tol: float = 2.0,
    eps: float = 0.1,
) -> np.ndarray:
    """Mesh-free normalized median test (Westerweel & Scarano) over k-NN neighbors."""
    pts = np.column_stack((x, y))
    k_eff = min(k + 1, len(pts))
    if k_eff <= 2:
        return np.isnan(u) | np.isnan(v)

    tree = cKDTree(pts)
    _, nn_idx = tree.query(pts, k=k_eff)
    nbrs = nn_idx[:, 1:]

    u_nbr = u[nbrs]
    v_nbr = v[nbrs]
    u_med = np.nanmedian(u_nbr, axis=1)
    v_med = np.nanmedian(v_nbr, axis=1)

    res_u = np.abs(u - u_med) / (np.nanmedian(np.abs(u_nbr - u_med[:, None]), axis=1) + eps)
    res_v = np.abs(v - v_med) / (np.nanmedian(np.abs(v_nbr - v_med[:, None]), axis=1) + eps)
    return (np.hypot(res_u, res_v) > tol) | np.isnan(u) | np.isnan(v)


def interpolate_to_grid(
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    neighbors: int = 16,
    smoothing: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project valid unstructured vectors onto a regular grid via local RBF."""
    valid = np.isfinite(u) & np.isfinite(v)
    pts = np.column_stack((x[valid], y[valid]))
    vals = np.column_stack((u[valid], v[valid]))
    if len(pts) == 0:
        raise ValueError("No finite vectors available for grid interpolation.")
    if len(pts) < 3 or np.linalg.matrix_rank(pts - pts[0]) < 2:
        tree = cKDTree(pts)
        q_pts = np.column_stack((grid_x.ravel(), grid_y.ravel()))
        _, nn = tree.query(q_pts)
        return vals[nn, 0].reshape(grid_x.shape), vals[nn, 1].reshape(grid_y.shape)
    k_eff = min(neighbors, len(pts))
    rbf = RBFInterpolator(
        pts, vals, neighbors=k_eff, kernel="thin_plate_spline", smoothing=smoothing
    )
    q_pts = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    pred = rbf(q_pts)
    return pred[:, 0].reshape(grid_x.shape), pred[:, 1].reshape(grid_y.shape)


def _deform_frame_b(
    frame_b: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    order: int = 3,
    coarse_step: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp frame_b back toward frame_a using coarse-grid RBF + bilinear upsampling."""
    h, w = frame_b.shape
    cy = np.linspace(0.0, h - 1.0, max(4, h // coarse_step + 1), dtype=np.float64)
    cx = np.linspace(0.0, w - 1.0, max(4, w // coarse_step + 1), dtype=np.float64)
    gy_c, gx_c = np.meshgrid(cy, cx, indexing="ij")
    u_c, v_c = interpolate_to_grid(x, y, u, v, gx_c, gy_c, neighbors=16, smoothing=1e-1)

    gy, gx = np.meshgrid(
        np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij"
    )
    sy = gy * ((len(cy) - 1) / (h - 1.0))
    sx = gx * ((len(cx) - 1) / (w - 1.0))
    u_dense = map_coordinates(u_c, [sy, sx], order=1, mode="nearest")
    v_dense = map_coordinates(v_c, [sy, sx], order=1, mode="nearest")
    warped = map_coordinates(frame_b, [gy + v_dense, gx + u_dense], order=order, mode="nearest")
    return warped, u_dense, v_dense


def _compute_flow_sampling_scale(
    u_dense: np.ndarray,
    v_dense: np.ndarray,
    min_scale: float = 0.65,
    max_scale: float = 1.4,
) -> np.ndarray:
    """Compute local sampling-spacing multiplier from vorticity & velocity gradient (Yu & Xu 2016)."""
    u_s = gaussian_filter(u_dense, sigma=2.0)
    v_s = gaussian_filter(v_dense, sigma=2.0)
    uy, ux = np.gradient(u_s)
    vy, vx = np.gradient(v_s)
    curl = np.abs(vx - uy)
    grad = np.sqrt(ux * ux + uy * uy + vx * vx + vy * vy)

    scales = []
    for lam in (grad, curl):
        med = max(float(np.median(lam)), 1e-6)
        xi = lam / med
        rho = np.where(xi < 1.0, 1.5 - 0.5 * (xi ** 0.88), 0.6 + 0.4 * (xi ** -1.10))
        scales.append(np.clip(rho, min_scale, max_scale))
    return np.minimum(scales[0], scales[1])


def meshfree_fft_piv(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    target_particles: int = 10,
    buckets: Sequence[int] = (16, 24, 32, 48, 64),
    overlap_factor: float = 0.5,
    gaussian_apodize: bool = True,
    correlation_method: str = "circular",
    subpixel_method: str = "gaussian",
    sig2noise_method: str = "peak2peak",
    mask: np.ndarray | None = None,
    particles: np.ndarray | None = None,
    flow_scale: np.ndarray | None = None,
    backend: str = "auto",
) -> dict:
    """Run single-pass density-adaptive mesh-free FFT-PIV on an image pair."""
    fa = np.asarray(frame_a, dtype=np.float64)
    fb = np.asarray(frame_b, dtype=np.float64)
    if mask is not None:
        mask_bool = np.asarray(mask, dtype=bool)
        fa = np.where(mask_bool, 0.0, fa)
        fb = np.where(mask_bool, 0.0, fb)

    if particles is None:
        particles = detect_particles(fa, mask=mask)
    centers_yx, win_sizes, radii = place_adaptive_seeds(
        particles,
        fa.shape,
        target_particles=target_particles,
        buckets=buckets,
        overlap_factor=overlap_factor,
        mask=mask,
        flow_scale=flow_scale,
    )

    n_total = len(centers_yx)
    u = np.full(n_total, np.nan, dtype=np.float64)
    v = np.full(n_total, np.nan, dtype=np.float64)
    s2n = np.full(n_total, np.nan, dtype=np.float64)

    for win_size in np.unique(win_sizes):
        w_mask = win_sizes == win_size
        apod = _gaussian_apodization(int(win_size)) if gaussian_apodize else None
        win_a = _extract_bucket_windows(fa, centers_yx[w_mask], int(win_size), apod)
        win_b = _extract_bucket_windows(fb, centers_yx[w_mask], int(win_size), apod)

        corr = pyprocess.fft_correlate_images(
            win_a,
            win_b,
            correlation_method=correlation_method,
            normalized_correlation=True,
            backend=backend,
        )
        u_b, v_b = pyprocess.correlation_to_displacement(
            corr,
            n_rows=int(np.sum(w_mask)),
            n_cols=1,
            subpixel_method=subpixel_method,
            backend=backend,
        )
        s2n_b = pyprocess.sig2noise_ratio(
            corr,
            sig2noise_method=sig2noise_method,
            width=2,
            backend=backend,
        )
        u[w_mask] = u_b.ravel()
        v[w_mask] = v_b.ravel()
        s2n[w_mask] = s2n_b.ravel()

    x = centers_yx[:, 1]
    y = centers_yx[:, 0]
    invalid = knn_median_validation(x, y, u, v)

    return {
        "x": x,
        "y": y,
        "u": u,
        "v": v,
        "s2n": s2n,
        "win_size": win_sizes,
        "r_k": radii,
        "invalid": invalid,
        "particles_yx": particles,
    }


def meshfree_multipass_piv(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    target_particles_schedule: Sequence[int] = (24, 12, 8),
    buckets_schedule: Sequence[Sequence[int]] = (
        (48, 64),
        (24, 32, 48, 64),
        (16, 24, 32, 48, 64),
    ),
    overlap_factor: float = 0.5,
    gaussian_apodize: bool = True,
    flow_adaptive: bool = True,
    mask: np.ndarray | None = None,
    backend: str = "auto",
) -> dict:
    """Multi-pass density-adaptive mesh-free FFT-PIV with RBF image deformation."""
    if len(target_particles_schedule) == 0 or len(target_particles_schedule) != len(
        buckets_schedule
    ):
        raise ValueError(
            "target_particles_schedule and buckets_schedule must be non-empty and of equal length."
        )
    fa = np.asarray(frame_a, dtype=np.float64)
    fb = np.asarray(frame_b, dtype=np.float64)
    if mask is not None:
        mask_bool = np.asarray(mask, dtype=bool)
        fa = np.where(mask_bool, 0.0, fa)
        fb = np.where(mask_bool, 0.0, fb)
    if mask is not None:
        mask_bool = np.asarray(mask, dtype=bool)
        fa = np.where(mask_bool, 0.0, fa)
        fb = np.where(mask_bool, 0.0, fb)

    particles = detect_particles(fa, mask=mask)
    res = meshfree_fft_piv(
        fa,
        fb,
        target_particles=target_particles_schedule[0],
        buckets=buckets_schedule[0],
        overlap_factor=overlap_factor,
        gaussian_apodize=gaussian_apodize,
        mask=mask,
        particles=particles,
        backend=backend,
    )

    for target_p, buckets in zip(target_particles_schedule[1:], buckets_schedule[1:]):
        valid = (~res["invalid"]) & np.isfinite(res["u"]) & np.isfinite(res["v"])
        if np.sum(valid) == 0:
            break
        fb_warped, u_dense, v_dense = _deform_frame_b(
            fb, res["x"][valid], res["y"][valid], res["u"][valid], res["v"][valid]
        )
        flow_scale = (
            _compute_flow_sampling_scale(u_dense, v_dense) if flow_adaptive else None
        )
        res = meshfree_fft_piv(
            fa,
            fb_warped,
            target_particles=target_p,
            buckets=buckets,
            overlap_factor=overlap_factor,
            gaussian_apodize=gaussian_apodize,
            mask=mask,
            particles=particles,
            flow_scale=flow_scale,
            backend=backend,
        )
        iy = np.clip(np.rint(res["y"]).astype(np.int64), 0, fa.shape[0] - 1)
        ix = np.clip(np.rint(res["x"]).astype(np.int64), 0, fa.shape[1] - 1)
        res["u"] = res["u"] + u_dense[iy, ix]
        res["v"] = res["v"] + v_dense[iy, ix]
        res["invalid"] = knn_median_validation(res["x"], res["y"], res["u"], res["v"])

    return res
