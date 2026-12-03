"""Benchmark & visualize: Regular-Grid windef vs Mesh-Free PIV, both with Lucas-Kanade Optical Flow."""

from __future__ import annotations

import os
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.benchmark_meshfree_vs_grid import (
    case_cylinder_dense_wake,
    case_high_dr_jet,
    case_high_swirl_vortex,
    run_multigrid_3pass,
)
from openpiv.hybrid_piv import refine_with_optical_flow
from openpiv.meshfree_piv import meshfree_multipass_piv


def save_hybrid_figure(
    out_path: str,
    name: str,
    fa: np.ndarray,
    ut: np.ndarray,
    vt: np.ndarray,
    ref_g: dict,
    rmse_g_dense: float,
    rmse_g_of: float,
    t_grid_of: float,
    ref_m: dict,
    rmse_m_dense: float,
    rmse_m_of: float,
    t_mf_of: float,
    mask: np.ndarray | None = None,
) -> None:
    """Save a 4-panel comparison: seeding, Grid+OF, Mesh-Free+OF, and error difference."""
    h, w = fa.shape
    step = 24
    ys = np.arange(16, h - 16, step)
    xs = np.arange(16, w - 16, step)
    qy, qx = np.meshgrid(ys, xs, indexing="ij")

    mag_g = np.hypot(ref_g["u"], ref_g["v"])
    mag_m = np.hypot(ref_m["u"], ref_m["v"])
    vmax = float(np.nanpercentile(np.hypot(ut, vt), 99))

    err_g = np.hypot(ref_g["u"] - ut, ref_g["v"] - vt)
    err_m = np.hypot(ref_m["u"] - ut, ref_m["v"] - vt)

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6), constrained_layout=True)

    # 1. Seeding
    axes[0].imshow(fa, cmap="gray_r", origin="upper")
    if mask is not None:
        axes[0].contour(mask, levels=[0.5], colors="crimson", linewidths=1.5)
    axes[0].set_title(f"{name}\nSeeding & Geometry")
    axes[0].set_xlabel("x (px)")
    axes[0].set_ylabel("y (px)")

    # 2. Grid 3-pass + LK Optical Flow
    im1 = axes[1].imshow(mag_g, cmap="viridis", origin="upper", vmin=0, vmax=vmax)
    axes[1].quiver(
        qx, qy, ref_g["u"][qy, qx], ref_g["v"][qy, qx],
        color="white", scale=180, width=0.0035, alpha=0.85,
    )
    if mask is not None:
        axes[1].contour(mask, levels=[0.5], colors="crimson", linewidths=1.5)
    axes[1].set_title(
        f"Grid 3-pass + LK OptFlow ({t_grid_of*1000:.0f} ms)\n"
        f"RMSE: {rmse_g_dense:.3f} -> {rmse_g_of:.3f} px"
    )
    axes[1].set_xlabel("x (px)")

    # 3. Mesh-Free 3-pass + LK Optical Flow
    axes[2].imshow(mag_m, cmap="viridis", origin="upper", vmin=0, vmax=vmax)
    axes[2].quiver(
        qx, qy, ref_m["u"][qy, qx], ref_m["v"][qy, qx],
        color="white", scale=180, width=0.0035, alpha=0.85,
    )
    if mask is not None:
        axes[2].contour(mask, levels=[0.5], colors="crimson", linewidths=1.5)
    axes[2].set_title(
        f"Mesh-Free 3-pass + LK OptFlow ({t_mf_of*1000:.0f} ms)\n"
        f"RMSE: {rmse_m_dense:.3f} -> {rmse_m_of:.3f} px"
    )
    axes[2].set_xlabel("x (px)")

    # 4. Error advantage map: err(Grid+OF) - err(MeshFree+OF)
    diff = err_g - err_m
    if mask is not None:
        diff = np.where(mask, np.nan, diff)
    im3 = axes[3].imshow(diff, cmap="RdBu", origin="upper", vmin=-1.0, vmax=1.0)
    if mask is not None:
        axes[3].contour(mask, levels=[0.5], colors="black", linewidths=1.2)
    axes[3].set_title("Error Diff: |Grid+OF| - |MeshFree+OF|\n(Blue = Mesh-Free more accurate)")
    axes[3].set_xlabel("x (px)")

    fig.colorbar(im1, ax=axes[1:3], fraction=0.025, pad=0.02, label="|V| (px/frame)")
    fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04, label="Error diff (px)")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)
    for slug, builder in (
        ("cylinder_dense_wake", case_cylinder_dense_wake),
        ("high_dr_jet", case_high_dr_jet),
        ("high_swirl_vortex", case_high_swirl_vortex),
    ):
        name, fa, fb, vel_fn, mask, _ = builder()
        h, w = fa.shape
        gy, gx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
        fluid = (~mask) if mask is not None else np.ones((h, w), dtype=bool)
        interior = np.zeros((h, w), dtype=bool)
        interior[16:-16, 16:-16] = True
        eval_mask = fluid & interior
        ut, vt = vel_fn(gx, gy)

        t0 = time.perf_counter()
        xg, yg, ug, vg, valid_g, _ = run_multigrid_3pass(fa, fb, mask=mask)
        t_grid = time.perf_counter() - t0
        t0 = time.perf_counter()
        ref_g = refine_with_optical_flow(
            fa, fb, xg[valid_g], yg[valid_g], ug[valid_g], vg[valid_g],
            optical_flow="lucas_kanade", mask=mask,
        )
        t_grid_of = t_grid + (time.perf_counter() - t0)

        t0 = time.perf_counter()
        res_mf = meshfree_multipass_piv(fa, fb, mask=mask, backend="scipy")
        t_mf = time.perf_counter() - t0
        valid_m = (~res_mf["invalid"]) & np.isfinite(res_mf["u"]) & np.isfinite(res_mf["v"])
        t0 = time.perf_counter()
        ref_m = refine_with_optical_flow(
            fa, fb, res_mf["x"][valid_m], res_mf["y"][valid_m], res_mf["u"][valid_m], res_mf["v"][valid_m],
            optical_flow="lucas_kanade", mask=mask,
        )
        t_mf_of = t_mf + (time.perf_counter() - t0)

        rmse_g_dense = np.sqrt(np.mean((ref_g["u_piv"][eval_mask] - ut[eval_mask]) ** 2 + (ref_g["v_piv"][eval_mask] - vt[eval_mask]) ** 2))
        rmse_g_of = np.sqrt(np.mean((ref_g["u"][eval_mask] - ut[eval_mask]) ** 2 + (ref_g["v"][eval_mask] - vt[eval_mask]) ** 2))
        rmse_m_dense = np.sqrt(np.mean((ref_m["u_piv"][eval_mask] - ut[eval_mask]) ** 2 + (ref_m["v_piv"][eval_mask] - vt[eval_mask]) ** 2))
        rmse_m_of = np.sqrt(np.mean((ref_m["u"][eval_mask] - ut[eval_mask]) ** 2 + (ref_m["v"][eval_mask] - vt[eval_mask]) ** 2))

        print(f"\n=== {name} ===")
        print(f"  Grid 3-pass + LK OptFlow:      {t_grid_of*1000:6.1f} ms | Dense RMSE: {rmse_g_dense:.3f} -> {rmse_g_of:.3f} px")
        print(f"  Mesh-Free 3-pass + LK OptFlow: {t_mf_of*1000:6.1f} ms | Dense RMSE: {rmse_m_dense:.3f} -> {rmse_m_of:.3f} px")

        fig_path = os.path.join(out_dir, f"hybrid_{slug}.png")
        save_hybrid_figure(
            fig_path, name, fa, ut, vt, ref_g, rmse_g_dense, rmse_g_of, t_grid_of,
            ref_m, rmse_m_dense, rmse_m_of, t_mf_of, mask,
        )
        print(f"  Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
