"""Hybrid Mesh-Free FFT-PIV + pluggable Optical Flow refinement."""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np
from scipy.ndimage import convolve, gaussian_filter

from openpiv.meshfree_piv import _deform_frame_b, meshfree_multipass_piv

OpticalFlowCallable = Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]

_LAPLACIAN_KERNEL = np.array(
    [[1.0 / 12.0, 1.0 / 6.0, 1.0 / 12.0],
     [1.0 / 6.0, 0.0, 1.0 / 6.0],
     [1.0 / 12.0, 1.0 / 6.0, 1.0 / 12.0]],
    dtype=np.float64,
)


def _image_derivatives(
    fa: np.ndarray, fb: np.ndarray, pre_sigma: float = 0.8
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute scale-normalized spatial and temporal derivatives (Ix, Iy, It)."""
    scale = max(float(np.std(fa)), 1e-6)
    a = gaussian_filter(np.asarray(fa, dtype=np.float64) / scale, sigma=pre_sigma)
    b = gaussian_filter(np.asarray(fb, dtype=np.float64) / scale, sigma=pre_sigma)
    iy_a, ix_a = np.gradient(a)
    iy_b, ix_b = np.gradient(b)
    ix = 0.5 * (ix_a + ix_b)
    iy = 0.5 * (iy_a + iy_b)
    it = b - a
    return ix, iy, it


def horn_schunck(
    fa: np.ndarray,
    fb: np.ndarray,
    alpha: float = 1.5,
    num_iter: int = 80,
    pre_sigma: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Classic Horn-Schunck optical flow for small residual displacements."""
    ix, iy, it = _image_derivatives(fa, fb, pre_sigma=pre_sigma)
    u = np.zeros_like(ix)
    v = np.zeros_like(iy)
    denom = alpha * alpha + ix * ix + iy * iy

    for _ in range(num_iter):
        u_avg = convolve(u, _LAPLACIAN_KERNEL, mode="nearest")
        v_avg = convolve(v, _LAPLACIAN_KERNEL, mode="nearest")
        term = (ix * u_avg + iy * v_avg + it) / denom
        u = u_avg - ix * term
        v = v_avg - iy * term
    return u, v


def liu_shen(
    fa: np.ndarray,
    fb: np.ndarray,
    alpha: float = 1.5,
    num_iter: int = 60,
    pre_sigma: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Physics-based Liu-Shen PIV optical flow initialized by Horn-Schunck.

    Solves the projected transport equation div(I * u) + dI/dt = 0 with
    Laplacian smoothness regularization (Liu et al. 2015; OpenOpticalFlow_PIV).
    """
    scale = max(float(np.std(fa)), 1e-6)
    a = gaussian_filter(np.asarray(fa, dtype=np.float64) / scale, sigma=pre_sigma)
    b = gaussian_filter(np.asarray(fb, dtype=np.float64) / scale, sigma=pre_sigma)
    u, v = horn_schunck(a, b, alpha=alpha, num_iter=max(20, num_iter // 2), pre_sigma=0.0)

    iy, ix = np.gradient(0.5 * (a + b))
    it = b - a
    i_mid = 0.5 * (a + b)
    i2 = i_mid * i_mid

    for _ in range(num_iter):
        u_avg = convolve(u, _LAPLACIAN_KERNEL, mode="nearest")
        v_avg = convolve(v, _LAPLACIAN_KERNEL, mode="nearest")
        uy, ux = np.gradient(u)
        vy, vx = np.gradient(v)
        div_iu = i_mid * (ux + vy) + ix * u_avg + iy * v_avg + it
        denom = alpha * alpha + ix * ix + iy * iy + i2 + 1e-6
        step = div_iu / denom
        u = u_avg - 0.5 * ix * step
        v = v_avg - 0.5 * iy * step
    return u, v


def lucas_kanade(
    fa: np.ndarray,
    fb: np.ndarray,
    window_sigma: float = 3.0,
    eig_reg: float = 1e-2,
    pre_sigma: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gaussian-weighted local Lucas-Kanade optical flow."""
    ix, iy, it = _image_derivatives(fa, fb, pre_sigma=pre_sigma)
    sxx = gaussian_filter(ix * ix, sigma=window_sigma) + eig_reg
    syy = gaussian_filter(iy * iy, sigma=window_sigma) + eig_reg
    sxy = gaussian_filter(ix * iy, sigma=window_sigma)
    sxt = gaussian_filter(ix * it, sigma=window_sigma)
    syt = gaussian_filter(iy * it, sigma=window_sigma)

    det = sxx * syy - sxy * sxy + 1e-12
    u = (-syy * sxt + sxy * syt) / det
    v = (sxy * sxt - sxx * syt) / det
    return u, v


def tvl1_skimage(fa: np.ndarray, fb: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    """Optional scikit-image TV-L1 optical flow backend."""
    from skimage.registration import optical_flow_tvl1

    v, u = optical_flow_tvl1(fa, fb, **kwargs)
    return u, v


def farneback_cv2(
    fa: np.ndarray,
    fb: np.ndarray,
    pyr_scale: float = 0.5,
    levels: int = 3,
    winsize: int = 11,
    iterations: int = 3,
    poly_n: int = 5,
    poly_sigma: float = 1.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Optional OpenCV Farneback dense optical flow backend."""
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python is required for optical_flow='farneback'."
        ) from exc

    a_u8 = np.clip((fa - fa.min()) / max(float(fa.max() - fa.min()), 1e-6) * 255.0, 0, 255).astype(np.uint8)
    b_u8 = np.clip((fb - fb.min()) / max(float(fb.max() - fb.min()), 1e-6) * 255.0, 0, 255).astype(np.uint8)
    flow = cv2.calcOpticalFlowFarneback(
        a_u8, b_u8, None, pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, 0
    )
    return flow[..., 0].astype(np.float64), flow[..., 1].astype(np.float64)


def opyflow_adapter(fa: np.ndarray, fb: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    """Optional opyflow dense optical flow adapter (requires `opyflow`)."""
    try:
        import opyflow
    except ImportError as exc:
        raise ImportError(
            "opyflow is required for optical_flow='opyflow' (pip install opyflow)."
        ) from exc

    if hasattr(opyflow, "optical_flow"):
        u, v = opyflow.optical_flow(fa, fb, **kwargs)
        return np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    raise ImportError("Installed opyflow package does not expose `optical_flow(fa, fb)`.")


OPTICAL_FLOW_SOLVERS: Dict[str, OpticalFlowCallable] = {
    "horn_schunck": horn_schunck,
    "liu_shen": liu_shen,
    "lucas_kanade": lucas_kanade,
    "tvl1": tvl1_skimage,
    "farneback": farneback_cv2,
    "opyflow": opyflow_adapter,
}


def register_optical_flow(name: str, solver: OpticalFlowCallable) -> None:
    """Register an external optical flow solver (e.g., opyflow, OpenOpticalFlow)."""
    OPTICAL_FLOW_SOLVERS[name] = solver


def _normalize_pair(
    fa: np.ndarray, fb: np.ndarray, mask: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """Match mean and std of frame_a and warped frame_b over fluid pixels."""
    if mask is not None:
        fluid = ~np.asarray(mask, dtype=bool)
    else:
        fluid = np.ones(fa.shape, dtype=bool)
    a_vals = fa[fluid]
    b_vals = fb[fluid]
    a_norm = (fa - a_vals.mean()) / max(float(a_vals.std()), 1e-6)
    b_norm = (fb - b_vals.mean()) / max(float(b_vals.std()), 1e-6)
    if mask is not None:
        a_norm = np.where(fluid, a_norm, 0.0)
        b_norm = np.where(fluid, b_norm, 0.0)
    return a_norm, b_norm


def refine_with_optical_flow(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    optical_flow: Union[str, OpticalFlowCallable] = "lucas_kanade",
    optical_flow_kwargs: Optional[dict] = None,
    mask: Optional[np.ndarray] = None,
    max_residual: float = 2.0,
) -> dict:
    """Refine any PIV predictor (regular-grid or mesh-free) with a final optical flow pass.

    Parameters
    ----------
    frame_a, frame_b : 2D arrays
        Original image pair.
    x, y, u, v : 1D or 2D arrays
        Predictor coordinates and displacements from regular-grid ``windef``/``pyprocess``
        or unstructured ``meshfree_multipass_piv``.
    optical_flow : str or callable
        Optical flow solver (default ``"lucas_kanade"``).
    mask : 2D bool array, optional
        Solid/masked pixels excluded from intensity normalization and output.
    max_residual : float
        Clamp for pixel-scale optical flow residual ``(du, dv)``.
    """
    fa = np.asarray(frame_a, dtype=np.float64)
    fb = np.asarray(frame_b, dtype=np.float64)
    if mask is not None:
        mask_bool = np.asarray(mask, dtype=bool)
        fa = np.where(mask_bool, 0.0, fa)
        fb = np.where(mask_bool, 0.0, fb)
    else:
        mask_bool = None

    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    u_arr = np.asarray(np.ma.filled(u, np.nan), dtype=np.float64).ravel()
    v_arr = np.asarray(np.ma.filled(v, np.nan), dtype=np.float64).ravel()

    valid = np.isfinite(x_arr) & np.isfinite(y_arr) & np.isfinite(u_arr) & np.isfinite(v_arr)
    fb_warped, u_piv, v_piv = _deform_frame_b(
        fb, x_arr[valid], y_arr[valid], u_arr[valid], v_arr[valid]
    )

    fa_n, fb_n = _normalize_pair(fa, fb_warped, mask_bool)

    if callable(optical_flow):
        solver = optical_flow
    elif optical_flow in OPTICAL_FLOW_SOLVERS:
        solver = OPTICAL_FLOW_SOLVERS[optical_flow]
    else:
        raise ValueError(
            f"Unknown optical_flow '{optical_flow}'. Available: {list(OPTICAL_FLOW_SOLVERS)}"
        )

    du, dv = solver(fa_n, fb_n, **(optical_flow_kwargs or {}))
    du = np.clip(du, -max_residual, max_residual)
    dv = np.clip(dv, -max_residual, max_residual)

    u_total = u_piv + du
    v_total = v_piv + dv
    if mask_bool is not None:
        u_total = np.where(mask_bool, np.nan, u_total)
        v_total = np.where(mask_bool, np.nan, v_total)

    iy = np.clip(np.rint(y_arr).astype(np.int64), 0, fa.shape[0] - 1)
    ix = np.clip(np.rint(x_arr).astype(np.int64), 0, fa.shape[1] - 1)
    u_pts = u_total[iy, ix].reshape(np.asarray(x).shape)
    v_pts = v_total[iy, ix].reshape(np.asarray(x).shape)

    return {
        "u": u_total,
        "v": v_total,
        "u_pts": u_pts,
        "v_pts": v_pts,
        "u_piv": u_piv,
        "v_piv": v_piv,
        "du": du,
        "dv": dv,
    }


def hybrid_meshfree_optical_flow(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    optical_flow: Union[str, OpticalFlowCallable] = "lucas_kanade",
    optical_flow_kwargs: Optional[dict] = None,
    mask: Optional[np.ndarray] = None,
    max_residual: float = 2.0,
    backend: str = "auto",
) -> dict:
    """Run multi-pass mesh-free FFT-PIV followed by dense optical flow refinement."""
    piv_res = meshfree_multipass_piv(frame_a, frame_b, mask=mask, backend=backend)
    valid = (~piv_res["invalid"]) & np.isfinite(piv_res["u"]) & np.isfinite(piv_res["v"])
    out = refine_with_optical_flow(
        frame_a,
        frame_b,
        piv_res["x"][valid],
        piv_res["y"][valid],
        piv_res["u"][valid],
        piv_res["v"][valid],
        optical_flow=optical_flow,
        optical_flow_kwargs=optical_flow_kwargs,
        mask=mask,
        max_residual=max_residual,
    )
    out["meshfree"] = piv_res
    return out
