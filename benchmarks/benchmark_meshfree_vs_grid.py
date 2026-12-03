"""Multi-case benchmark: 3-pass Multigrid windef (64->32->16) vs 3-pass Adaptive Mesh-Free FFT-PIV."""

from __future__ import annotations

import os
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from openpiv import filters, validation, windef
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


def case_cylinder_dense_wake(shape=(512, 512), seed=10):
    """Cylinder wake: fast sparse freestream (U=12 px) + slow reverse dense near-wake."""
    rng = np.random.default_rng(seed)
    h, w = shape
    cx, cy, r_cyl = 160.0, h / 2.0, 42.0
    yy, xx = np.mgrid[0:h, 0:w]
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r_cyl ** 2

    def vel(x, y):
        dx, dy = x - cx, y - cy
        r2 = np.maximum(dx * dx + dy * dy, r_cyl ** 2)
        u_inf = 12.0
        # Potential flow baseline
        u_pot = u_inf * (1.0 - (r_cyl ** 2) * (dx * dx - dy * dy) / (r2 * r2))
        v_pot = -u_inf * (2.0 * (r_cyl ** 2) * dx * dy) / (r2 * r2)

        # Smooth wake blend downstream (x > cx + 0.3 * r_cyl) with twin recirculation eddies
        sx = np.clip((x - (cx + 0.5 * r_cyl)) / (2.6 * r_cyl), 0.0, 1.0)
        wy = np.exp(-((dy / (1.15 * r_cyl)) ** 2))
        wake_w = np.where(x > cx, sx * wy, 0.0)
        # Recirculation velocity: reverse (-3 px) in near wake recovering downstream
        recirc = np.exp(-((x - (cx + 1.8 * r_cyl)) / (1.4 * r_cyl)) ** 2)
        u_wake = u_inf * (0.25 - 0.50 * recirc)
        v_wake = -2.8 * (dy / r_cyl) * recirc * np.exp(-((dy / (1.1 * r_cyl)) ** 2))

        u = (1.0 - wake_w) * u_pot + wake_w * u_wake
        v = (1.0 - wake_w) * v_pot + wake_w * v_wake
        return u, v

    # Sparse freestream across entire domain
    px_free = rng.uniform(6, w - 6, size=900)
    py_free = rng.uniform(6, h - 6, size=900)
    # Dense surface-released particles in the near & mid wake
    px_wake = rng.uniform(cx + 0.5 * r_cyl, w - 6, size=3200)
    py_wake = cy + rng.normal(0.0, 1.05 * r_cyl, size=3200)
    px = np.concatenate((px_free, px_wake))
    py = np.concatenate((py_free, py_wake))

    in_bounds = (px >= 4) & (px <= w - 4) & (py >= 4) & (py <= h - 4)
    in_cyl = np.hypot(px - cx, py - cy) <= r_cyl + 1.5
    keep = in_bounds & (~in_cyl)
    px, py = px[keep], py[keep]

    u_p, v_p = vel(px, py)
    fa, fb = render_particles(px, py, u_p, v_p, shape=shape, seed=seed)
    fa[mask] = 0.0
    fb[mask] = 0.0

    def is_dense(x, y):
        return (x > cx + 0.5 * r_cyl) & (np.abs(y - cy) < 1.3 * r_cyl)

    return "Cylinder Wake (Dense Wake / Sparse Stream)", fa, fb, vel, mask, is_dense


def case_high_dr_jet(shape=(512, 512), seed=11):
    """High-speed densely seeded jet (U=13 px) into slow sparse ambient (U=0.4 px)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    cy = h / 2.0

    def vel(x, y):
        dy = y - cy
        u = 0.4 + 12.6 * np.exp(-((dy / 48.0) ** 2))
        v = 0.8 * np.sin(2.0 * np.pi * x / 140.0) * np.exp(-((dy / 65.0) ** 2))
        return u, v

    px_jet = rng.uniform(6, w - 6, size=3000)
    py_jet = cy + rng.normal(0.0, 48.0, size=3000)
    px_amb = rng.uniform(6, w - 6, size=700)
    py_amb = rng.uniform(6, h - 6, size=700)
    px = np.concatenate((px_jet, px_amb))
    py = np.concatenate((py_jet, py_amb))
    keep = (px >= 4) & (px <= w - 4) & (py >= 4) & (py <= h - 4)
    px, py = px[keep], py[keep]

    u_p, v_p = vel(px, py)
    fa, fb = render_particles(px, py, u_p, v_p, shape=shape, seed=seed)

    def is_dense(x, y):
        return np.abs(y - cy) < 65.0

    return "High-DR Jet (Dense Core / Sparse Ambient)", fa, fb, vel, None, is_dense


def case_high_swirl_vortex(shape=(512, 512), seed=12):
    """High-swirl Lamb-Oseen vortex (Vmax=10.5 px) with centrifuged sparse core."""
    rng = np.random.default_rng(seed)
    h, w = shape
    cx, cy = w / 2.0, h / 2.0

    def vel(x, y):
        dx, dy = x - cx, y - cy
        r2 = dx * dx + dy * dy + 1e-12
        r = np.sqrt(r2)
        vt = (4000.0 / (2.0 * np.pi * r)) * (1.0 - np.exp(-r2 / (45.0 ** 2)))
        return -vt * (dy / r), vt * (dx / r)

    px_all = rng.uniform(4, w - 4, size=5500)
    py_all = rng.uniform(4, h - 4, size=5500)
    r_all = np.hypot(px_all - cx, py_all - cy)
    keep = (r_all >= 65.0) | (rng.random(len(px_all)) < 0.12)
    px, py = px_all[keep], py_all[keep]
    u_p, v_p = vel(px, py)
    fa, fb = render_particles(px, py, u_p, v_p, shape=shape, seed=seed)

    def is_dense(x, y):
        return np.hypot(x - cx, y - cy) >= 65.0

    return "High-Swirl Centrifuged Vortex", fa, fb, vel, None, is_dense


def run_multigrid_3pass(fa, fb, mask=None):
    """Fair 3-pass multigrid regular-grid windef (64 -> 32 -> 16) with outlier replacement."""
    settings = windef.PIVSettings()
    settings.windowsizes = (64, 32, 16)
    settings.overlap = (32, 16, 8)
    settings.num_iterations = 3
    settings.correlation_method = "circular"
    settings.normalized_correlation = True
    settings.sig2noise_validate = False
    settings.sig2noise_method = "peak2peak"
    settings.sig2noise_mask = 2
    settings.subpixel_method = "gaussian"
    settings.use_vectorized = False
    settings.backend = "scipy"
    if mask is not None:
        settings.static_mask = mask

    x, y, u, v, _ = windef.first_pass(fa, fb, settings)
    for it in (1, 2):
        m = validation.local_median_val(u, v, u_threshold=2.0, v_threshold=2.0, size=1)
        if mask is not None:
            iy = np.clip(np.rint(y).astype(np.int64), 0, fa.shape[0] - 1)
            ix = np.clip(np.rint(x).astype(np.int64), 0, fa.shape[1] - 1)
            m = m | mask[iy, ix]
        u, v = filters.replace_outliers(
            u, v, flags=m, method="localmean", max_iter=3, kernel_size=2
        )
        u = np.ma.masked_array(u, mask=np.zeros_like(u, dtype=bool))
        v = np.ma.masked_array(v, mask=np.zeros_like(v, dtype=bool))
        x, y, u, v, _, _ = windef.multipass_img_deform(fa, fb, it, x, y, u, v, settings)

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
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)

    axes[0].imshow(fa, cmap="gray_r", origin="upper")
    if mask is not None:
        axes[0].contour(mask, levels=[0.5], colors="crimson", linewidths=1.5)
    axes[0].set_title(f"{name}\nSeeding & Geometry")
    axes[0].set_xlabel("x (px)")
    axes[0].set_ylabel("y (px)")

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
        scale=180,
        width=0.0035,
    )
    if mask is not None:
        axes[1].contour(mask, levels=[0.5], colors="crimson", linewidths=1.5)
    axes[1].set_title(
        f"Multigrid 3-pass (64->32->16): {t_grid*1000:.1f} ms\n"
        f"{valid_g.sum()} vecs | RMSE={rmse_g:.3f} px"
    )
    axes[1].set_xlim(0, fa.shape[1])
    axes[1].set_ylim(fa.shape[0], 0)
    axes[1].set_xlabel("x (px)")

    axes[2].imshow(fa, cmap="gray_r", origin="upper", alpha=0.25)
    qv = axes[2].quiver(
        res["x"][valid_v],
        res["y"][valid_v],
        res["u"][valid_v],
        res["v"][valid_v],
        res["win_size"][valid_v],
        cmap="plasma",
        clim=(16, 64),
        scale=180,
        width=0.004,
    )
    if mask is not None:
        axes[2].contour(mask, levels=[0.5], colors="crimson", linewidths=1.5)
    axes[2].set_title(
        f"Adaptive Mesh-Free 3-pass: {t_vor*1000:.1f} ms\n"
        f"{valid_v.sum()} vecs | Native RMSE={rmse_v:.3f} px"
    )
    axes[2].set_xlim(0, fa.shape[1])
    axes[2].set_ylim(fa.shape[0], 0)
    axes[2].set_xlabel("x (px)")

    fig.colorbar(qv, ax=axes[2], fraction=0.046, pad=0.04).set_label("Adaptive window (px)")
    fig.colorbar(qg, ax=axes[1], fraction=0.046, pad=0.04).set_label("|V| (px/frame)")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _time_median(fn, n_repeats: int = 5):
    """Run one warm-up call, then return (last_result, median_seconds)."""
    fn()
    times = []
    out = None
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, float(np.median(times))


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)
    for slug, builder in (
        ("cylinder_dense_wake", case_cylinder_dense_wake),
        ("high_dr_jet", case_high_dr_jet),
        ("high_swirl_vortex", case_high_swirl_vortex),
    ):
        name, fa, fb, vel_fn, mask, is_dense_fn = builder()

        (xg, yg, ug, vg, valid_g, fluid_g), t_grid = _time_median(
            lambda: run_multigrid_3pass(fa, fb, mask=mask)
        )
        ut_g, vt_g = vel_fn(xg, yg)
        err_g = np.hypot(ug - ut_g, vg - vt_g)
        dense_g = is_dense_fn(xg, yg)
        rmse_g = np.sqrt(np.mean(err_g[valid_g] ** 2))
        rmse_gd = np.sqrt(np.mean(err_g[valid_g & dense_g] ** 2))
        rmse_gs = np.sqrt(np.mean(err_g[valid_g & (~dense_g)] ** 2))

        res, t_mf = _time_median(
            lambda: meshfree_multipass_piv(fa, fb, mask=mask, backend="scipy")
        )
        valid_m = (~res["invalid"]) & np.isfinite(res["u"]) & np.isfinite(res["v"])
        ut_m, vt_m = vel_fn(res["x"], res["y"])
        err_m = np.hypot(res["u"] - ut_m, res["v"] - vt_m)
        dense_m = is_dense_fn(res["x"], res["y"])
        rmse_m = np.sqrt(np.mean(err_m[valid_m] ** 2))
        rmse_md = np.sqrt(np.mean(err_m[valid_m & dense_m] ** 2))
        rmse_ms = np.sqrt(np.mean(err_m[valid_m & (~dense_m)] ** 2))

        um_g, vm_g = interpolate_to_grid(
            res["x"][valid_m], res["y"][valid_m], res["u"][valid_m], res["v"][valid_m], xg, yg
        )
        err_mg = np.hypot(um_g - ut_g, vm_g - vt_g)
        rmse_mg = np.sqrt(np.mean(err_mg[fluid_g] ** 2))

        print(f"\n=== {name} ===")
        print(
            f"  Multigrid 3-pass (64->32->16): {t_grid*1000:6.1f} ms | vecs={fluid_g.sum():4d} | "
            f"valid={100*valid_g[fluid_g].mean():5.1f}% | RMSE={rmse_g:.3f} px "
            f"(dense={rmse_gd:.3f}, sparse={rmse_gs:.3f})"
        )
        print(
            f"  Mesh-Free 3-pass:              {t_mf*1000:6.1f} ms | vecs={res['x'].size:4d} | "
            f"valid={100*valid_m.mean():5.1f}% | Native RMSE={rmse_m:.3f} px "
            f"(dense={rmse_md:.3f}, sparse={rmse_ms:.3f}) | GridProj={rmse_mg:.3f} px"
        )
        fig_path = os.path.join(out_dir, f"{slug}_comparison.png")
        save_comparison_figure(
            fig_path, name, fa, xg, yg, ug, vg, valid_g, rmse_g, t_grid, res, valid_m, rmse_m, t_mf, mask
        )
        print(f"  Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
