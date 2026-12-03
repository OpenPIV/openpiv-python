"""Multi-case benchmark: 2-pass Density-Adaptive Mesh-Free FFT-PIV vs 2-pass Regular-Grid PIV."""

from __future__ import annotations

import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from openpiv import filters, pyprocess, validation, windef
from openpiv.meshfree_piv import interpolate_to_grid, meshfree_multipass_piv


def render_particles(
    px: np.ndarray,
    py: np.ndarray,
    u_p: np.ndarray,
    v_p: np.ndarray,
    shape: tuple[int, int] = (512, 512),
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    h, w = shape
    dp = rng.uniform(2.2, 3.0, size=len(px))
    amp = rng.uniform(150.0, 230.0, size=len(px))

    def _draw(xs, ys):
        img = np.zeros(shape, dtype=np.float64)
        for x0, y0, d, a in zip(xs, ys, dp, amp):
            sig = d / 2.0
            r = int(np.ceil(3.0 * sig))
            ix, iy = int(round(x0)), int(round(y0))
            x0_, x1_ = max(0, ix - r), min(w, ix + r + 1)
            y0_, y1_ = max(0, iy - r), min(h, iy + r + 1)
            if x0_ >= x1_ or y0_ >= y1_:
                continue
            yy, xx = np.mgrid[y0_:y1_, x0_:x1_]
            img[y0_:y1_, x0_:x1_] += a * np.exp(
                -((xx - x0) ** 2 + (yy - y0) ** 2) / (2.0 * sig * sig)
            )
        img += rng.normal(8.0, 2.0, size=shape)
        return np.clip(img, 0, 255)

    return _draw(px, py), _draw(px + u_p, py + v_p)


def case_centrifuged_vortex(shape=(512, 512), seed=1):
    """Vortex with particle-depleted core (classic centrifugal depletion)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    cx, cy = w / 2.0, h / 2.0

    def vel(x, y):
        dx, dy = x - cx, y - cy
        r2 = dx * dx + dy * dy + 1e-12
        r = np.sqrt(r2)
        vt = (1100.0 / (2.0 * np.pi * r)) * (1.0 - np.exp(-r2 / (45.0 ** 2)))
        return -vt * (dy / r), vt * (dx / r)

    # Dense outer field + very sparse core (r < 60)
    px_all = rng.uniform(4, w - 4, size=5500)
    py_all = rng.uniform(4, h - 4, size=5500)
    r_all = np.hypot(px_all - cx, py_all - cy)
    keep = (r_all >= 60.0) | (rng.random(len(px_all)) < 0.12)
    px, py = px_all[keep], py_all[keep]
    u_p, v_p = vel(px, py)
    fa, fb = render_particles(px, py, u_p, v_p, shape=shape, seed=seed)
    return "Centrifuged-Core Vortex", fa, fb, vel, None


def case_sparse_shear_layer(shape=(512, 512), seed=2):
    """Sharp tanh shear layer with 12x seeding density contrast."""
    rng = np.random.default_rng(seed)
    h, w = shape
    cy = h / 2.0

    def vel(x, y):
        u = 3.5 * np.tanh((y - cy) / 24.0)
        v = 0.6 * np.sin(2.0 * np.pi * x / 128.0) * np.exp(-((y - cy) ** 2) / (60.0 ** 2))
        return u, v

    x1 = rng.uniform(4, w - 4, size=3500)
    y1 = rng.uniform(4, cy + 20, size=3500)
    x2 = rng.uniform(4, w - 4, size=350)
    y2 = rng.uniform(cy + 20, h - 4, size=350)
    px, py = np.concatenate((x1, x2)), np.concatenate((y1, y2))
    u_p, v_p = vel(px, py)
    fa, fb = render_particles(px, py, u_p, v_p, shape=shape, seed=seed)
    return "12x-Contrast Shear Layer", fa, fb, vel, None


def case_masked_cylinder(shape=(512, 512), seed=3):
    """Potential flow around circular cylinder with sparse downstream wake."""
    rng = np.random.default_rng(seed)
    h, w = shape
    cx, cy, r_cyl = w / 2.0, h / 2.0, 48.0
    yy, xx = np.mgrid[0:h, 0:w]
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r_cyl ** 2

    def vel(x, y):
        dx, dy = x - cx, y - cy
        r2 = np.maximum(dx * dx + dy * dy, r_cyl ** 2)
        u_inf = 4.0
        u = u_inf * (1.0 - (r_cyl ** 2) * (dx * dx - dy * dy) / (r2 * r2))
        v = -u_inf * (2.0 * (r_cyl ** 2) * dx * dy) / (r2 * r2)
        return u, v

    px_all = rng.uniform(4, w - 4, size=5000)
    py_all = rng.uniform(4, h - 4, size=5000)
    in_cyl = np.hypot(px_all - cx, py_all - cy) <= r_cyl
    in_wake = (px_all > cx) & (np.abs(py_all - cy) < 1.3 * r_cyl)
    keep = (~in_cyl) & ((~in_wake) | (rng.random(len(px_all)) < 0.15))
    px, py = px_all[keep], py_all[keep]
    u_p, v_p = vel(px, py)
    fa, fb = render_particles(px, py, u_p, v_p, shape=shape, seed=seed)
    fa[mask] = 0.0
    fb[mask] = 0.0
    return "Masked Cylinder + Sparse Wake", fa, fb, vel, mask


def run_grid_2pass(fa, fb, mask=None):
    """2-pass regular-grid windef (32 -> 16)."""
    settings = windef.PIVSettings()
    settings.windowsizes = (32, 16)
    settings.overlap = (16, 8)
    settings.num_iterations = 2
    settings.correlation_method = "circular"
    settings.normalized_correlation = True
    settings.sig2noise_validate = False
    settings.sig2noise_method = "peak2peak"
    settings.sig2noise_mask = 2
    settings.subpixel_method = "gaussian"
    settings.use_vectorized = False

    x, y, u, v, _ = windef.first_pass(fa, fb, settings)
    mask_1 = validation.local_median_val(u, v, u_threshold=2.0, v_threshold=2.0, size=1)
    u, v = filters.replace_outliers(
        u,
        v,
        flags=mask_1,
        method="localmean",
        max_iter=3,
        kernel_size=2,
    )
    u = np.ma.masked_array(u, mask=np.zeros_like(u, dtype=bool))
    v = np.ma.masked_array(v, mask=np.zeros_like(v, dtype=bool))
    x, y, u, v, _, _ = windef.multipass_img_deform(fa, fb, 1, x, y, u, v, settings)
    u = np.asarray(u)
    v = np.asarray(v)
    mask_out = validation.local_median_val(u, v, u_threshold=2.0, v_threshold=2.0, size=1)
    if mask is not None:
        iy = np.clip(np.rint(y).astype(np.int64), 0, fa.shape[0] - 1)
        ix = np.clip(np.rint(x).astype(np.int64), 0, fa.shape[1] - 1)
        fluid = ~mask[iy, ix]
    else:
        fluid = np.ones_like(x, dtype=bool)
    return x, y, u, v, (~mask_out) & fluid & np.isfinite(u) & np.isfinite(v), fluid


def save_comparison_figure(
    out_path: str,
    name: str,
    fa: np.ndarray,
    xg: np.ndarray,
    yg: np.ndarray,
    ug: np.ndarray,
    vg: np.ndarray,
    valid_g: np.ndarray,
    rmse_g: float,
    t_grid: float,
    res: dict,
    valid_v: np.ndarray,
    rmse_v: float,
    t_vor: float,
    mask: np.ndarray | None = None,
) -> None:
    """Save a 3-panel comparison: image seeding, regular-grid PIV, and adaptive mesh-free PIV."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)

    # Panel 1: Particle image (inverted grayscale for visibility)
    axes[0].imshow(fa, cmap="gray_r", origin="upper")
    if mask is not None:
        axes[0].contour(mask, levels=[0.5], colors="crimson", linewidths=1.5)
    axes[0].set_title(f"{name}\nSeeding & Geometry")
    axes[0].set_xlabel("x (px)")
    axes[0].set_ylabel("y (px)")

    # Panel 2: Regular-grid 2-pass
    stride = 2
    mag_g = np.hypot(ug, vg)
    axes[1].imshow(fa, cmap="gray_r", origin="upper", alpha=0.25)
    qg = axes[1].quiver(
        xg[::stride, ::stride],
        yg[::stride, ::stride],
        np.where(valid_g[::stride, ::stride], ug[::stride, ::stride], np.nan),
        np.where(valid_g[::stride, ::stride], vg[::stride, ::stride], np.nan),
        mag_g[::stride, ::stride],
        cmap="viridis",
        scale=65,
        width=0.0035,
    )
    if mask is not None:
        axes[1].contour(mask, levels=[0.5], colors="crimson", linewidths=1.5)
    axes[1].set_title(
        f"Grid 2-pass (32->16): {t_grid*1000:.1f} ms\n"
        f"{valid_g.sum()} vecs | RMSE={rmse_g:.3f} px"
    )
    axes[1].set_xlim(0, fa.shape[1])
    axes[1].set_ylim(fa.shape[0], 0)
    axes[1].set_xlabel("x (px)")

    # Panel 3: Density-adaptive mesh-free 2-pass colored by window size
    axes[2].imshow(fa, cmap="gray_r", origin="upper", alpha=0.25)
    qv = axes[2].quiver(
        res["x"][valid_v],
        res["y"][valid_v],
        res["u"][valid_v],
        res["v"][valid_v],
        res["win_size"][valid_v],
        cmap="plasma",
        clim=(16, 64),
        scale=65,
        width=0.004,
    )
    if mask is not None:
        axes[2].contour(mask, levels=[0.5], colors="crimson", linewidths=1.5)
    axes[2].set_title(
        f"Adaptive Mesh-Free 2-pass: {t_vor*1000:.1f} ms\n"
        f"{valid_v.sum()} vecs | Native RMSE={rmse_v:.3f} px"
    )
    axes[2].set_xlim(0, fa.shape[1])
    axes[2].set_ylim(fa.shape[0], 0)
    axes[2].set_xlabel("x (px)")

    cbar = fig.colorbar(qv, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.set_label("Adaptive window (px)")
    fig.colorbar(qg, ax=axes[1], fraction=0.046, pad=0.04).set_label("|V| (px/frame)")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)
    for slug, builder in (
        ("centrifuged_vortex", case_centrifuged_vortex),
        ("shear_layer", case_sparse_shear_layer),
        ("masked_cylinder", case_masked_cylinder),
    ):
        name, fa, fb, vel_fn, mask = builder()

        t0 = time.perf_counter()
        xg, yg, ug, vg, valid_g, fluid_g = run_grid_2pass(fa, fb, mask=mask)
        t_grid = time.perf_counter() - t0
        ut_g, vt_g = vel_fn(xg, yg)
        err_g = np.hypot(ug - ut_g, vg - vt_g)
        rmse_g = np.sqrt(np.mean(err_g[valid_g] ** 2)) if np.any(valid_g) else np.nan
        p95_g = np.percentile(err_g[valid_g], 95) if np.any(valid_g) else np.nan

        t0 = time.perf_counter()
        res = meshfree_multipass_piv(fa, fb, mask=mask)
        t_vor = time.perf_counter() - t0
        valid_v = (~res["invalid"]) & np.isfinite(res["u"]) & np.isfinite(res["v"])
        ut_v, vt_v = vel_fn(res["x"], res["y"])
        err_v = np.hypot(res["u"] - ut_v, res["v"] - vt_v)
        rmse_v = np.sqrt(np.mean(err_v[valid_v] ** 2)) if np.any(valid_v) else np.nan
        p95_v = np.percentile(err_v[valid_v], 95) if np.any(valid_v) else np.nan

        uv_g, vv_g = interpolate_to_grid(
            res["x"][valid_v], res["y"][valid_v], res["u"][valid_v], res["v"][valid_v], xg, yg
        )
        err_vg = np.hypot(uv_g - ut_g, vv_g - vt_g)
        rmse_vg = np.sqrt(np.mean(err_vg[fluid_g] ** 2))

        print(f"\n=== {name} ===")
        print(
            f"  Grid 2-pass (32->16): {t_grid*1000:6.1f} ms | vecs={fluid_g.sum():4d} | "
            f"valid={100*valid_g[fluid_g].mean():5.1f}% | RMSE={rmse_g:.3f} px | P95={p95_g:.3f} px"
        )
        print(
            f"  Mesh-Free 2-pass:       {t_vor*1000:6.1f} ms | vecs={res['x'].size:4d} | "
            f"valid={100*valid_v.mean():5.1f}% | Native RMSE={rmse_v:.3f} px (P95={p95_v:.3f}) | "
            f"RBF-on-Grid RMSE={rmse_vg:.3f} px"
        )
        fig_path = os.path.join(out_dir, f"{slug}_comparison.png")
        save_comparison_figure(
            fig_path, name, fa, xg, yg, ug, vg, valid_g, rmse_g, t_grid, res, valid_v, rmse_v, t_vor, mask
        )
        print(f"  Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
