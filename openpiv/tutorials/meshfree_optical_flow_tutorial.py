"""Interactive marimo tutorial: Mesh-Free PIV + Optical Flow across 3 canonical cases."""

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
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

    return (
        case_cylinder_dense_wake,
        case_high_dr_jet,
        case_high_swirl_vortex,
        meshfree_multipass_piv,
        mo,
        np,
        plt,
        refine_with_optical_flow,
        run_multigrid_3pass,
    )


@app.cell
def _(mo):
    mo.md("""
    # Getting Started: Mesh-Free FFT-PIV + Optical Flow Refinement

    This interactive tutorial compares **3-pass Regular-Grid `windef` (`64 -> 32 -> 16`)**
    against **3-pass Density-Adaptive Mesh-Free FFT-PIV**, both optionally refined
    with a final **Lucas-Kanade Optical Flow** pass (`refine_with_optical_flow`).
    """)


@app.cell
def _(mo):
    case_selector = mo.ui.dropdown(
        options={
            "1. Cylinder Wake (Dense Wake / Sparse Stream)": "cylinder",
            "2. High-DR Jet (Dense Core / Sparse Ambient)": "jet",
            "3. High-Swirl Centrifuged Vortex": "vortex",
            "4. Real Turbulent Jet (Experimental 1030x992)": "real_jet",
        },
        value="4. Real Turbulent Jet (Experimental 1030x992)",
        label="Flow Case",
    )
    optflow_selector = mo.ui.dropdown(
        options=["lucas_kanade", "horn_schunck", "liu_shen"],
        value="lucas_kanade",
        label="Final Optical Flow Method",
    )
    max_res_slider = mo.ui.slider(0.5, 3.0, value=2.0, step=0.25, label="Max Optical Flow Residual (px)")
    mo.hstack([case_selector, optflow_selector, max_res_slider], justify="start")
    return case_selector, max_res_slider, optflow_selector


@app.cell
def _(
    case_cylinder_dense_wake,
    case_high_dr_jet,
    case_high_swirl_vortex,
    case_selector,
    max_res_slider,
    meshfree_multipass_piv,
    np,
    optflow_selector,
    refine_with_optical_flow,
    run_multigrid_3pass,
):
    import os
    import time
    from openpiv import tools

    if case_selector.value == "real_jet":
        _data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "test_jet_real")
        if not os.path.isdir(_data_dir):
            _data_dir = "/Users/alex/Documents/Github/openpiv-wt-hybrid-optflow/openpiv/data/test_jet_real"
        fa = tools.imread(os.path.join(_data_dir, "jet_a.bmp")).astype(np.float64)
        fb = tools.imread(os.path.join(_data_dir, "jet_b.bmp")).astype(np.float64)
        mask = np.zeros(fa.shape, dtype=bool)
        mask[990:, :] = True
        name = "Real Turbulent Jet (Experimental 1030x992)"
        vel_fn = None
    else:
        builders = {
            "cylinder": case_cylinder_dense_wake,
            "jet": case_high_dr_jet,
            "vortex": case_high_swirl_vortex,
        }
        name, fa, fb, vel_fn, mask, _ = builders[case_selector.value]()

    h, w = fa.shape
    gy, gx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    fluid = (~mask) if mask is not None else np.ones((h, w), dtype=bool)
    interior = np.zeros((h, w), dtype=bool)
    interior[16:-16, 16:-16] = True
    eval_mask = fluid & interior

    t0 = time.perf_counter()
    xg, yg, ug, vg, valid_g, fluid_g = run_multigrid_3pass(fa, fb, mask=mask)
    t_g = time.perf_counter() - t0
    t0 = time.perf_counter()
    ref_g = refine_with_optical_flow(
        fa, fb, xg[valid_g], yg[valid_g], ug[valid_g], vg[valid_g],
        optical_flow=optflow_selector.value, mask=mask, max_residual=max_res_slider.value,
    )
    t_g_of = t_g + (time.perf_counter() - t0)

    t0 = time.perf_counter()
    res_m = meshfree_multipass_piv(fa, fb, mask=mask, backend="scipy")
    t_m = time.perf_counter() - t0
    valid_m = (~res_m["invalid"]) & np.isfinite(res_m["u"]) & np.isfinite(res_m["v"])
    t0 = time.perf_counter()
    ref_m = refine_with_optical_flow(
        fa, fb, res_m["x"][valid_m], res_m["y"][valid_m], res_m["u"][valid_m], res_m["v"][valid_m],
        optical_flow=optflow_selector.value, mask=mask, max_residual=max_res_slider.value,
    )
    t_m_of = t_m + (time.perf_counter() - t0)

    if vel_fn is not None:
        ut, vt = vel_fn(gx, gy)
        def _rmse(u_f, v_f):
            return float(np.sqrt(np.mean((u_f[eval_mask] - ut[eval_mask]) ** 2 + (v_f[eval_mask] - vt[eval_mask]) ** 2)))
        rmse_g, rmse_g_of = _rmse(ref_g["u_piv"], ref_g["v_piv"]), _rmse(ref_g["u"], ref_g["v"])
        rmse_m, rmse_m_of = _rmse(ref_m["u_piv"], ref_m["v_piv"]), _rmse(ref_m["u"], ref_m["v"])
    else:
        ut, vt = None, None
        rmse_g = rmse_g_of = rmse_m = rmse_m_of = None

    metrics = {
        "name": name,
        "has_truth": vel_fn is not None,
        "t_g_of": t_g_of * 1000.0,
        "t_m_of": t_m_of * 1000.0,
        "n_g": int(valid_g.sum()),
        "n_m": int(valid_m.sum()),
        "rmse_g": rmse_g,
        "rmse_g_of": rmse_g_of,
        "rmse_m": rmse_m,
        "rmse_m_of": rmse_m_of,
    }
    return fa, mask, metrics, ref_g, ref_m, res_m, ut, valid_m, vt


@app.cell
def _(fa, mask, metrics, mo, np, plt, ref_g, ref_m, res_m, ut, valid_m, vt):
    _h, _w = fa.shape
    _step = 44 if _h > 600 else 28
    ys = np.arange(24, _h - 24, _step)
    xs = np.arange(24, _w - 24, _step)
    qy, qx = np.meshgrid(ys, xs, indexing="ij")

    if metrics["has_truth"]:
        vmax = float(np.nanpercentile(np.hypot(ut, vt), 99))
    else:
        vmax = float(np.nanpercentile(np.hypot(ref_m["u"], ref_m["v"]), 98))

    _qscale = max(vmax * 16.0, 10.0)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), constrained_layout=True)

    # Top-left: Seeding & Geometry
    axes[0, 0].imshow(fa, cmap="gray_r", origin="upper")
    axes[0, 0].set_title(f"{metrics['name']}\nSeeding & Geometry")
    axes[0, 0].set_ylabel("y (px)")

    # Top-right: Error Diff (if synthetic) or Native Mesh-Free Vectors (if real data)
    if metrics["has_truth"]:
        _err_g = np.hypot(ref_g["u"] - ut, ref_g["v"] - vt)
        _err_m = np.hypot(ref_m["u"] - ut, ref_m["v"] - vt)
        _diff = np.where(mask, np.nan, _err_g - _err_m) if mask is not None else (_err_g - _err_m)
        _im3 = axes[0, 1].imshow(_diff, cmap="RdBu", origin="upper", vmin=-1.0, vmax=1.0)
        axes[0, 1].set_title("Error Diff vs. Ground Truth: err(Grid) - err(Mesh-Free)\n(Blue > 0: Mesh-Free closer to truth)")
        fig.colorbar(_im3, ax=axes[0, 1], fraction=0.046, pad=0.04, label="err(Grid) - err(Mesh-Free) [px]")
    else:
        axes[0, 1].imshow(fa, cmap="gray_r", origin="upper", alpha=0.25)
        _sc = axes[0, 1].quiver(
            res_m["x"][valid_m], res_m["y"][valid_m], res_m["u"][valid_m], res_m["v"][valid_m],
            res_m["win_size"][valid_m], cmap="plasma", clim=(16, 64),
            angles="xy", scale=_qscale, width=0.0045, headwidth=4.0, headlength=4.5,
        )
        axes[0, 1].set_xlim(0, _w); axes[0, 1].set_ylim(_h, 0)
        axes[0, 1].set_title(f"Native Mesh-Free Vectors ({metrics['n_m']} pts)\nColored by adaptive window (16-64 px)")
        fig.colorbar(_sc, ax=axes[0, 1], fraction=0.046, pad=0.04, label="Window size (px)")

    # Bottom-left: Grid + OptFlow
    axes[1, 0].imshow(np.hypot(ref_g["u"], ref_g["v"]), cmap="viridis", origin="upper", vmin=0, vmax=vmax)
    axes[1, 0].quiver(
        qx, qy, ref_g["u"][qy, qx], ref_g["v"][qy, qx],
        color="white", angles="xy", scale=_qscale, width=0.0045, headwidth=4.0, headlength=4.5,
    )
    _g_sub = f"RMSE: {metrics['rmse_g']:.3f} -> {metrics['rmse_g_of']:.3f} px" if metrics["has_truth"] else f"{metrics['n_g']} grid predictors"
    axes[1, 0].set_title(f"Grid 3-pass + OptFlow ({metrics['t_g_of']:.0f} ms)\n{_g_sub}")
    axes[1, 0].set_xlabel("x (px)"); axes[1, 0].set_ylabel("y (px)")

    # Bottom-right: Mesh-Free + OptFlow
    _im2 = axes[1, 1].imshow(np.hypot(ref_m["u"], ref_m["v"]), cmap="viridis", origin="upper", vmin=0, vmax=vmax)
    axes[1, 1].quiver(
        qx, qy, ref_m["u"][qy, qx], ref_m["v"][qy, qx],
        color="white", angles="xy", scale=_qscale, width=0.0045, headwidth=4.0, headlength=4.5,
    )
    _m_sub = f"RMSE: {metrics['rmse_m']:.3f} -> {metrics['rmse_m_of']:.3f} px" if metrics["has_truth"] else f"{metrics['n_m']} adaptive predictors"
    axes[1, 1].set_title(f"Mesh-Free 3-pass + OptFlow ({metrics['t_m_of']:.0f} ms)\n{_m_sub}")
    axes[1, 1].set_xlabel("x (px)")

    fig.colorbar(_im2, ax=axes[1, :], fraction=0.025, pad=0.03, label="|V| (px/frame)")

    if mask is not None:
        for _ax in (axes[0, 0], axes[1, 0], axes[1, 1]):
            _ax.contour(mask, levels=[0.5], colors="crimson", linewidths=1.5)
        if metrics["has_truth"]:
            axes[0, 1].contour(mask, levels=[0.5], colors="black", linewidths=1.2)

    if metrics["has_truth"]:
        summary = mo.md(
            f"""
            | Method | Runtime (ms) | Predictor Dense RMSE (px) | + Optical Flow RMSE (px) |
            | :--- | :---: | :---: | :---: |
            | **Grid 3-pass (`windef`)** | {metrics['t_g_of']:.1f} | {metrics['rmse_g']:.3f} | {metrics['rmse_g_of']:.3f} |
            | **Mesh-Free 3-pass** | {metrics['t_m_of']:.1f} | {metrics['rmse_m']:.3f} | **{metrics['rmse_m_of']:.3f}** |
            """
        )
    else:
        summary = mo.md(
            f"""
            | Method | Runtime (ms) | Valid Predictor Vectors | Notes |
            | :--- | :---: | :---: | :--- |
            | **Grid 3-pass (`windef`)** | {metrics['t_g_of']:.1f} | {metrics['n_g']} | Includes unseeded dark corners |
            | **Mesh-Free 3-pass** | **{metrics['t_m_of']:.1f}** | {metrics['n_m']} | Automatically focuses on seeded jet |
            """
        )
    mo.vstack([summary, fig])


if __name__ == "__main__":
    app.run()
