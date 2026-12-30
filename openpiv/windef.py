"""
Created on Fri Oct  4 14:04:04 2019

@author: Theo
@modified: Alex, Erich
"""

import pathlib
import platform
from contextlib import suppress
from copy import deepcopy
from datetime import datetime, timezone
from itertools import count
from typing import Optional

import numpy as np
import scipy.ndimage as scn
from scipy.interpolate import RectBivariateSpline
from skimage.util import invert

from openpiv import (
    __version__,
    _plots,
    filters,
    preprocess,
    pyprocess,
    scaling,
    smoothn,
    tools,
    validation,
)
from openpiv.pyprocess import (
    extended_search_area_piv,
    get_field_shape,
    get_rect_coordinates,
)
from openpiv import settings as settings_io
from openpiv.result import PIVResult
from openpiv.settings import PIVSettings
from openpiv.tools import Multiprocesser, transform_coordinates

from openpiv._backend import (
    HAS_RUST,
    fft_backend,
    fused_correlation,
    openpiv_rust,
    resolve_backend,
)

Settings = PIVSettings


def _check_frame_pair(frame_a, frame_b):
    # np.where would silently broadcast a single row or column during masking.
    if frame_a.shape != frame_b.shape:
        raise ValueError("Both frames must have the same shape.")


def _static_mask(settings, shape):
    """Accept either a full-frame mask or one already cropped to the ROI."""
    if settings.static_mask is None:
        return None
    mask = np.asarray(settings.static_mask, dtype=bool)
    if mask.shape != shape and settings.roi != "full":
        y0, y1, x0, x1 = settings.roi
        mask = mask[y0:y1, x0:x1]
    if mask.shape != shape:
        raise ValueError("static_mask shape must match the image or prepared ROI.")
    return mask


def prepare_images(
    file_a: pathlib.Path,
    file_b: pathlib.Path,
    settings: "PIVSettings",
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """prepares two images for the PIV pass

    Args:
        file_a (pathlib.Path): filename of frame A
        file_b (pathlib.Path): filename of frame B
        settings (_type_): windef.Settings()
    """
    frame_a = tools.imread(file_a)
    frame_b = tools.imread(file_b)
    _check_frame_pair(frame_a, frame_b)

    # crop to roi
    if settings.roi == "full":
        pass
    else:
        frame_a = frame_a[
            settings.roi[0] : settings.roi[1], settings.roi[2] : settings.roi[3]
        ]
        frame_b = frame_b[
            settings.roi[0] : settings.roi[1], settings.roi[2] : settings.roi[3]
        ]

    if settings.invert is True:
        frame_a = invert(frame_a)
        frame_b = invert(frame_b)

    if settings.show_all_plots:
        _plots.overlay(frame_a, frame_b)

    image_mask = _static_mask(settings, frame_a.shape)
    if image_mask is not None:
        frame_a = np.where(image_mask, 0, frame_a)
        frame_b = np.where(image_mask, 0, frame_b)

        if settings.show_all_plots:
            _plots.masked_frames(frame_a, frame_b)

    method = settings.dynamic_masking_method
    if method == "edge":
        method = "edges"
    if method in ("edges", "intensity", "combined"):
        frame_a, mask_a = preprocess.dynamic_masking(
            frame_a,
            method=method,
            filter_size=settings.dynamic_masking_filter_size,
            threshold=settings.dynamic_masking_threshold,
        )
        frame_b, mask_b = preprocess.dynamic_masking(
            frame_b,
            method=method,
            filter_size=settings.dynamic_masking_filter_size,
            threshold=settings.dynamic_masking_threshold,
        )

        dynamic_mask = np.logical_and(mask_a, mask_b)
        image_mask = (
            dynamic_mask if image_mask is None else np.logical_or(image_mask, dynamic_mask)
        )

        if settings.show_all_plots:
            _plots.dynamic_masks(frame_a, mask_a, frame_b, mask_b)

    return (frame_a, frame_b, image_mask)


class PIVProcessor:
    """Run one or more PIV passes on prepared 2D image pairs.

    Set settings.num_iterations to 1 for a single interrogation. Each
    additional pass deforms the images using the previous displacement field.
    The processor can be reused across pairs and validates settings at each call.
    """

    def __init__(self, settings: PIVSettings | None = None):
        self.settings = settings if settings is not None else PIVSettings()

    def process_result(
        self,
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        image_mask: np.ndarray | None = None,
    ) -> PIVResult:
        """Return a structured :class:`PIVResult` in pixels with y upward.

        Separates invalid-vector ``flags``, sampled ``image_mask``, and final-pass
        ``s2n`` values while recording ``dt``, ``scaling_factor``, coordinate
        orientation (``"physical"``), and quantity (``"displacement"``).
        Inputs are prepared images; display and file output options are ignored.
        """
        _check_frame_pair(frame_a, frame_b)
        mask = _static_mask(self.settings, frame_a.shape)
        if image_mask is not None:
            image_mask = np.asarray(image_mask, dtype=bool)
            if image_mask.shape != frame_a.shape:
                raise ValueError("image_mask shape must match the prepared frames.")
            mask = image_mask if mask is None else np.logical_or(mask, image_mask)
        if mask is not None:
            frame_a = np.where(mask, 0, frame_a)
            frame_b = np.where(mask, 0, frame_b)
        x, y, u, v, grid_mask, flags, s2n = self._run_passes(frame_a, frame_b, mask)
        u = np.ma.fix_invalid(u, fill_value=0.0).filled(0.0)
        v = np.ma.fix_invalid(v, fill_value=0.0).filled(0.0)
        x, y, u, v = transform_coordinates(x, y, u, v)
        last_pass = self.settings.num_iterations - 1
        return PIVResult(
            x=x,
            y=y,
            u=u,
            v=v,
            flags=np.asarray(np.ma.filled(flags, False), dtype=bool),
            image_mask=grid_mask if mask is not None else None,
            s2n=s2n,
            coordinates="physical",
            quantity="displacement",
            dt=float(self.settings.dt),
            scaling_factor=float(self.settings.scaling_factor),
            length_unit="pixels",
            time_unit="s",
            scaled=False,
            metadata={
                "num_iterations": int(self.settings.num_iterations),
                "window_size": self.settings.windowsizes[last_pass],
                "overlap": self.settings.overlap[last_pass],
                "backend": self.settings.backend,
                "sig2noise_method": self.settings.sig2noise_method,
            },
        )

    def process(
        self,
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        image_mask: np.ndarray | None = None,
    ):
        """Return x, y, u, v and invalid-vector flags, in pixels with y upward.

        Inputs are prepared images. File loading, ROI selection and dynamic
        masking belong to prepare_images. Batch output applies dt and scaling.
        Pass the third output of prepare_images as image_mask. True pixels
        are excluded in addition to the static mask, for this pair only.
        Masked u and v have zero underlying values. Flags indicate outliers.
        Display and file output options are ignored here.
        """
        return self.process_result(
            frame_a, frame_b, image_mask=image_mask
        ).to_processor_tuple()

    def _first_field(self, frame_a, frame_b, image_mask, diagnostics):
        settings = self.settings
        # "first pass"
        x, y, u, v, s2n = first_pass(frame_a, frame_b, settings)

        if diagnostics is not None:
            diagnostics.first_pass(x, y, u, v)

        grid_mask = (
            np.zeros_like(u, dtype=bool)
            if image_mask is None
            else preprocess.prepare_mask_on_grid(x, y, image_mask)
        )

        # mask the velocity
        u = np.ma.masked_array(u, mask=grid_mask)
        v = np.ma.masked_array(v, mask=grid_mask)

        if diagnostics is not None:
            diagnostics.masked_grid(x, y, u, v)

        if settings.validation_first_pass:
            flags = validation.typical_validation(
                u, v, s2n, settings, show_plots=diagnostics is not None
            )
        else:
            flags = np.zeros_like(u, dtype=bool)

        # Missing measurements remain invalid even when thresholds are disabled.
        missing = (
            ~np.isfinite(np.ma.getdata(u)) | ~np.isfinite(np.ma.getdata(v))
        ) & ~grid_mask
        flags = np.ma.masked_array(
            np.asarray(np.ma.filled(flags, False), dtype=bool) | missing,
            mask=grid_mask,
        )

        if diagnostics is not None:
            diagnostics.validated(x, y, u, v)

        # Later passes interpolate this field, so they need gaps filled.
        if settings.replace_vectors or settings.num_iterations > 1:
            u, v = filters.replace_outliers(
                u,
                v,
                flags,
                method=settings.filter_method,
                max_iter=settings.max_filter_iteration,
                kernel_size=settings.filter_kernel_size,
            )

        if settings.smoothn:
            u, *_ = smoothn.smoothn(u, s=settings.smoothn_p)
            v, *_ = smoothn.smoothn(v, s=settings.smoothn_p)

            # enforce grid_mask that possibly destroyed by smoothing
            u = np.ma.masked_array(u, mask=grid_mask)
            v = np.ma.masked_array(v, mask=grid_mask)

        if diagnostics is not None:
            diagnostics.filtered(1, x, y, u, v)

        return x, y, u, v, grid_mask, flags, s2n

    def _run_passes(self, frame_a, frame_b, image_mask, *, diagnostics=None):
        settings = self.settings
        settings.validate()
        x, y, u, v, grid_mask, flags, s2n = self._first_field(
            frame_a, frame_b, image_mask, diagnostics
        )
        for i in range(1, settings.num_iterations):
            x, y, u, v, grid_mask, flags, s2n = multipass_img_deform(
                frame_a,
                frame_b,
                i,
                x,
                y,
                u,
                v,
                settings,
                image_mask=image_mask,
                show_plots=diagnostics is not None,
                return_s2n=True,
            )

            # If the smoothing is active, we do it at each pass
            # but not the last one
            if settings.smoothn is True and i < settings.num_iterations - 1:
                u, _dummy_u1, _dummy_u2, _dummy_u3 = smoothn.smoothn(
                    u, s=settings.smoothn_p
                )
                v, _dummy_v1, _dummy_v2, _dummy_v3 = smoothn.smoothn(
                    v, s=settings.smoothn_p
                )
            if not isinstance(u, np.ma.MaskedArray):
                raise ValueError("not a masked array anymore")

            if diagnostics is not None:
                diagnostics.filtered(i + 1, x, y, u, v)

        return x, y, u, v, grid_mask, flags, s2n


def process_image_pair(args, settings, save_path):
    """Read one pair, run the shared passes, and write the calibrated field."""
    file_a, file_b, counter = args
    frame_a, frame_b, image_mask = prepare_images(file_a, file_b, settings)
    if settings.show_all_plots:
        _plots.input_frames(frame_a, frame_b)

    processor = PIVProcessor(settings)
    x, y, u, v, grid_mask, flags, _s2n = processor._run_passes(
        frame_a, frame_b, image_mask,
        diagnostics=_plots if settings.show_all_plots else None,
    )

    # Convert image displacements to calibrated velocities with positive y upward.
    x, y, u, v = scaling.uniform(
        x, y, u / settings.dt, v / settings.dt, scaling_factor=settings.scaling_factor
    )
    x, y, u, v = transform_coordinates(x, y, u, v)

    txt_file = save_path / f"field_A{counter:04d}.txt"
    print(f"Saving to {txt_file}")
    tools.save(txt_file, x, y, u, v, flags, grid_mask, fmt=settings.fmt)

    if settings.show_plot or settings.save_plot:
        _plots.batch_field(
            txt_file.with_suffix(".png"), x, y, u, v, flags, grid_mask,
            scale=settings.scale_plot, save=settings.save_plot, show=settings.show_plot,
        )

    print(f"Image Pair {counter + 1}")
    print(file_a.stem, file_b.stem)


class _PIVWorker:
    """Picklable worker callable for multiprocessing PIV evaluation across image pairs."""

    def __init__(self, settings: "PIVSettings", save_path: pathlib.Path):
        self.settings = settings
        self.save_path = save_path

    def __call__(self, args):
        return process_image_pair(args, self.settings, self.save_path)


def _results_directory(settings):
    """Reserve a fresh directory even when concurrent batches share a suffix."""
    window = settings.windowsizes[settings.num_iterations - 1]
    base = settings.save_path / f"OpenPIV_results_{window}_{settings.save_folder_suffix}"
    for number in count(1):
        path = base if number == 1 else base.with_name(f"{base.name}_{number}")
        try:
            path.mkdir(parents=True)
        except FileExistsError:
            continue
        return path


def _run_metadata(settings):
    # The FFT backend can differ from the backend used for other processing.
    engine = fft_backend(settings.backend, pyprocess.HAS_RUST, settings.correlation_method)
    fused = fused_correlation(engine, settings.correlation_method, settings.use_vectorized)
    precision = "input-dependent"
    if engine == "rust":
        use_f32 = (
            fused
            and settings.correlation_method == "circular"
            and settings.precision in ("f32", "float32")
        )
        precision = "f32" if use_f32 else "f64"
    return {
        "openpiv_version": __version__,
        "python_version": platform.python_version(),
        "execution_timestamp": datetime.now(timezone.utc).isoformat(),
        "backend_requested": settings.backend,
        "backend_used": engine,
        "correlation_path": "fused" if fused else "separate",
        "displacement_backend": "numpy" if settings.use_vectorized else engine,
        "precision_requested": settings.precision,
        "fft_precision": precision,
    }


def piv(settings: "PIVSettings") -> pathlib.Path:
    """Run a batch and return its unique results directory with settings and metadata."""
    # Snapshot mutable settings once so the saved mask and worker inputs agree.
    settings = deepcopy(settings)
    settings.validate()
    settings.filepath_images = pathlib.Path(settings.filepath_images).absolute()
    settings.save_path = pathlib.Path(settings.save_path).absolute()
    metadata = _run_metadata(settings)
    task = Multiprocesser(
        data_dir=settings.filepath_images,
        pattern_a=settings.frame_pattern_a,
        pattern_b=settings.frame_pattern_b,
    )
    save_path = _results_directory(settings)
    metadata_path = save_path / "run_metadata.yaml"

    def write_status(status):
        metadata["status"] = status
        settings_io._write_yaml(metadata_path, metadata)

    try:
        write_status("running")
        settings.to_yaml(save_path / "settings.yaml")
        # Forking after a serial Rust pass can leave workers without Rayon threads.
        parallel_rust = settings.n_cpus > 1 and metadata["backend_used"] == "rust"
        task.run(
            func=_PIVWorker(settings, save_path),
            n_cpus=settings.n_cpus,
            start_method="spawn" if parallel_rust else None,
        )
        write_status("completed")
    except BaseException as error:
        try:
            write_status("failed")
        except Exception as status_error:
            error.add_note(f"Could not record failed status: {status_error}")
            # Remove only our own empty reservation. Keep any partial results.
            with suppress(OSError):
                save_path.rmdir()
        raise
    return save_path


def _rect_bivariate_spline(
    y1, x1, z, gy, gx, kx, ky, backend="auto"
):
    """Evaluate a bivariate B-spline on a grid, Rust (kx=ky=3, s=0) or SciPy.

    Matches ``scipy.interpolate.RectBivariateSpline(y1, x1, z, kx, ky, s=0)(gy, gx)``.
    Rust path is used only for ``kx == ky == 3`` and ``backend in ('auto','rust')``
    when ``openpiv_rust.rect_bivariate_spline`` is available; otherwise SciPy.
    """
    # Rust rect_bivariate_spline matches scipy RectBivariateSpline(kx=ky=3, s=0)
    # only INSIDE the knot range; scipy extrapolates outside, Rust does not.
    # Gate on in-knot evaluation; otherwise fall back to scipy (preserves parity).
    inside = bool(
        np.size(gy) and np.size(gx)
        and np.min(gy) >= np.min(y1) and np.max(gy) <= np.max(y1)
        and np.min(gx) >= np.min(x1) and np.max(gx) <= np.max(x1)
    )
    use_rust = (
        kx == 3
        and ky == 3
        and inside
        and backend in ("auto", "rust")
        and HAS_RUST
        and hasattr(openpiv_rust, "rect_bivariate_spline")
    )
    if use_rust:
        return openpiv_rust.rect_bivariate_spline(
            np.ascontiguousarray(y1, dtype=np.float64),
            np.ascontiguousarray(x1, dtype=np.float64),
            np.ascontiguousarray(z, dtype=np.float64),
            np.ascontiguousarray(gy, dtype=np.float64),
            np.ascontiguousarray(gx, dtype=np.float64),
        )
    return RectBivariateSpline(y1, x1, z, kx=kx, ky=ky, s=0)(gy, gx)


def create_deformation_field(
    frame, x, y, u, v, interpolation_order=3, return_meshgrid=True, backend="auto"
):
    """
    Deform an image by window deformation where a new grid is defined based
    on the grid and displacements of the previous pass and pixel values are
    interpolated onto the new grid.

    Parameters
    ----------
    frame : 2d np.ndarray, dtype=np.int32
        an two dimensions array of integers containing grey levels of
        the first frame.

    x : 2d np.ndarray
        a two dimensional array containing the x coordinates of the
        interrogation window centers, in pixels.

    y : 2d np.ndarray
        a two dimensional array containing the y coordinates of the
        interrogation window centers, in pixels.

    u : 2d np.ndarray
        a two dimensional array containing the u velocity component,
        in pixels/seconds.

    v : 2d np.ndarray
        a two dimensional array containing the v velocity component,
        in pixels/seconds.

    interpolation_order: scalar
        the degree of the interpolation of the B-splines over the rectangular mesh

    Returns
    -------
        x,y : new grid (after meshgrid)
        u,v : deformation field
    """
    y1 = y[:, 0]  # extract first coloumn from meshgrid
    x1 = x[0, :]  # extract first row from meshgrid
    side_x = np.arange(frame.shape[1])  # extract the image grid
    side_y = np.arange(frame.shape[0])

    # interpolating displacements onto a new meshgrid
    ut = _rect_bivariate_spline(
        y1, x1, u, side_y, side_x, interpolation_order, interpolation_order, backend
    )
    # the way how to use the interpolation functions differs from matlab
    vt = _rect_bivariate_spline(
        y1, x1, v, side_y, side_x, interpolation_order, interpolation_order, backend
    )

    if return_meshgrid:
        x, y = np.meshgrid(side_x, side_y)
        return x, y, ut, vt

    return side_x, side_y, ut, vt


def _deform_image(
    frame: np.ndarray,
    coord_y: np.ndarray,
    coord_x: np.ndarray,
    order: int = 3,
    backend: str = "auto",
) -> np.ndarray:
    """Deform a 2D image using Rust or SciPy map_coordinates."""
    available = HAS_RUST and hasattr(openpiv_rust, "deform_image_2d")
    if resolve_backend(backend, available) == "rust" and order in (1, 3):
        return openpiv_rust.deform_image_2d(
            np.ascontiguousarray(frame, dtype=np.float32),
            np.ascontiguousarray(coord_y, dtype=np.float32),
            np.ascontiguousarray(coord_x, dtype=np.float32),
            order=int(order),
        )

    return scn.map_coordinates(
        frame,
        (coord_y, coord_x),
        order=order,
        mode="nearest",
    )


def deform_windows(
    frame,
    x,
    y,
    u,
    v,
    interpolation_order=1,
    interpolation_order2=3,
    debugging=False,
    backend: str = "auto",
):
    """
    Deform an image by window deformation where a new grid is defined based
    on the grid and displacements of the previous pass and pixel values are
    interpolated onto the new grid.

    Parameters
    ----------
    frame : 2d np.ndarray, dtype=np.int32
        an two dimensions array of integers containing grey levels of
        the first frame.

    x : 2d np.ndarray
        a two dimensional array containing the x coordinates of the
        interrogation window centers, in pixels.

    y : 2d np.ndarray
        a two dimensional array containing the y coordinates of the
        interrogation window centers, in pixels.

    u : 2d np.ndarray
        a two dimensional array containing the u velocity component,
        in pixels/seconds.

    v : 2d np.ndarray
        a two dimensional array containing the v velocity component,
        in pixels/seconds.

    interpolation_order: scalar
        the degree of the frame interpolation (deformation) of the image

    interpolation_order2: scalar
        the degree of the interpolation of the B-splines over the rectangular mesh

    Returns
    -------
    frame_def:
        a deformed image based on the meshgrid and displacements of the
        previous pass
    """

    # Validate the backend before doing any spline work so an invalid or
    # unavailable backend fails fast with a useful error.
    resolve_backend(backend, HAS_RUST and hasattr(openpiv_rust, "deform_image_2d"))

    frame = np.asarray(frame, dtype=np.float32)
    side_x, side_y, ut, vt = create_deformation_field(
        frame, x, y, u, v, interpolation_order=interpolation_order2, return_meshgrid=False, backend=backend
    )
    frame_def = _deform_image(
        frame,
        side_y[:, None] - vt,
        side_x[None, :] + ut,
        order=interpolation_order,
        backend=backend,
    )

    if debugging:
        _plots.deformation(side_x, side_y, ut, vt, frame, frame_def)

    return frame_def


def first_pass(frame_a, frame_b, settings):
    # window_size,
    # overlap,
    # iterations,
    # correlation_method="circular",
    # normalized_correlation=False,
    # subpixel_method="gaussian",
    # do_sig2noise=False,
    # sig2noise_method="peak2peak",
    # sig2noise_mask=2,
    # settings):
    """
    First pass of the PIV evaluation.

    This function does the PIV evaluation of the first pass. It returns
    the coordinates of the interrogation window centres, the displacment
    u and v for each interrogation window as well as the mask which indicates
    wether the displacement vector was interpolated or not.


    Parameters
    ----------
    frame_a : 2d np.ndarray
        the first image

    frame_b : 2d np.ndarray
        the second image

    window_size : int
         the size of the interrogation window

    overlap : int
        the overlap of the interrogation window, typically it is window_size/2

    subpixel_method: string
        the method used for the subpixel interpolation.
        one of the following methods to estimate subpixel location of the peak:
        'centroid' [replaces default if correlation map is negative],
        'gaussian' [default if correlation map is positive],
        'parabolic'

    Returns
    -------
    x : 2d np.array
        array containg the x coordinates of the interrogation window centres

    y : 2d np.array
        array containg the y coordinates of the interrogation window centres

    u : 2d np.array
        array containing the u displacement for every interrogation window

    v : 2d np.array
        array containing the u displacement for every interrogation window

    s2n: 2d np.array of the signal to noise ratio

    """

    #     if do_sig2noise is False or iterations != 1:
    #         sig2noise_method = None  # this indicates to get out nans

    u, v, s2n = extended_search_area_piv(
        frame_a,
        frame_b,
        window_size=settings.windowsizes[0],
        overlap=settings.overlap[0],
        search_area_size=settings.windowsizes[0],
        width=settings.sig2noise_mask,
        subpixel_method=settings.subpixel_method,
        sig2noise_method=settings.sig2noise_method,
        correlation_method=settings.correlation_method,
        normalized_correlation=settings.normalized_correlation,
        use_vectorized=settings.use_vectorized,
        backend=getattr(settings, "backend", "auto"),
        precision=getattr(settings, "precision", "f64"),
    )

    shapes = np.array(
        get_field_shape(frame_a.shape, settings.windowsizes[0], settings.overlap[0])
    )
    u = u.reshape(shapes)
    v = v.reshape(shapes)
    s2n = s2n.reshape(shapes)

    x, y = get_rect_coordinates(
        frame_a.shape, settings.windowsizes[0], settings.overlap[0]
    )

    return x, y, u, v, s2n


def _spline_samples(field):
    """Extend the nearest measured velocity into gaps for deformation only."""
    values = np.ma.getdata(field)
    missing = np.ma.getmaskarray(field) | ~np.isfinite(values)
    if not missing.any():
        return values
    if missing.all():
        return np.zeros_like(values)
    indices = scn.distance_transform_edt(
        missing, return_distances=False, return_indices=True
    )
    return values[tuple(indices)]


def multipass_img_deform(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    current_iteration: int,
    x_old: np.ndarray,
    y_old: np.ndarray,
    u_old: np.ndarray,
    v_old: np.ndarray,
    settings: "PIVSettings",
    backend: str | None = None,
    *,
    image_mask: np.ndarray | None = None,
    show_plots: bool | None = None,
    return_s2n: bool = False,
):
    """
    Multi pass of the PIV evaluation.

    This function does the PIV evaluation of the second and other passes.
    It returns the coordinates of the interrogation window centres,
    the displacement u, v for each interrogation window as well as
    the signal to noise ratio array (which is full of NaNs if opted out)


    Parameters
    ----------
    frame_a : 2d np.ndarray
        the first image

    frame_b : 2d np.ndarray
        the second image

    window_size : tuple of ints
        the size of the interrogation window

    overlap : tuple of ints
        the overlap of the interrogation window, e.g. window_size/2

    x_old : 2d np.ndarray
        the x coordinates of the vector field of the previous pass

    y_old : 2d np.ndarray
        the y coordinates of the vector field of the previous pass

    u_old : 2d np.ndarray
        the u displacement of the vector field of the previous pass
        in case of the image mask - u_old and v_old are MaskedArrays

    v_old : 2d np.ndarray
        the v displacement of the vector field of the previous pass

    subpixel_method: string
        the method used for the subpixel interpolation.
        one of the following methods to estimate subpixel location of the peak:
        'centroid' [replaces default if correlation map is negative],
        'gaussian' [default if correlation map is positive],
        'parabolic'

    interpolation_order : int
        the order of the spline interpolation used for the image deformation

    image_mask : ndarray, optional
        Combined image exclusions for this pair. Defaults to the static mask.
        Both input frames must already have excluded pixels zeroed, as returned
        by prepare_images. This function samples exclusions on the new grid.

    show_plots : bool, optional
        Override settings.show_all_plots for this pass.

    Returns
    -------
    x : 2d np.array
        array containg the x coordinates of the interrogation window centres

    y : 2d np.array
        array containg the y coordinates of the interrogation window centres

    u : 2d np.array
        array containing the horizontal displacement for every interrogation
        window [pixels]

    u : 2d np.array
        array containing the vertical displacement for every interrogation
        window it returns values in [pixels]

    grid_mask : 2d boolean np.array with the image mask in the x,y coordinates

    flags : 2D np.array of integers, flags marking 0 - valid, 1 - invalid vectors

    """

    if not isinstance(u_old, np.ma.MaskedArray):
        raise ValueError("Expected masked array")

    # calculate the y and y coordinates of the interrogation window centres.
    # Hence, the
    # edges must be extracted to provide the sufficient input. x_old and y_old
    # are the coordinates of the old grid. x_int and y_int are the coordinates
    # of the new grid

    # Fail with a clear message instead of a raw IndexError when the number
    # of requested iterations exceeds the per-pass configuration.
    if current_iteration >= len(settings.windowsizes) or current_iteration >= len(
        settings.overlap
    ):
        raise ValueError(
            f"Pass index {current_iteration} out of range: "
            f"num_iterations={getattr(settings, 'num_iterations', None)}, "
            f"windowsizes has {len(settings.windowsizes)} entries, "
            f"overlap has {len(settings.overlap)} entries. "
            "Provide one window size and overlap per pass."
        )

    window_size = settings.windowsizes[current_iteration]  # integer only
    overlap = settings.overlap[
        current_iteration
    ]  # integer only, won't work for rectangular windows

    x, y = get_rect_coordinates(frame_a.shape, window_size, overlap)

    # The interpolation function dont like meshgrids as input.
    # plus the coordinate system for y is now from top to bottom
    # and RectBivariateSpline wants an increasing set

    # 1D arrays for the interpolation
    y_old = y_old[:, 0]
    x_old = x_old[0, :]

    y_int = y[:, 0]
    x_int = x[0, :]

    # Resolve backend once for both spline interpolation and image warping.
    if backend is None:
        backend = getattr(settings, "backend", "auto")

    # interpolating the displacements from the old grid onto the new grid
    # y befor x because of numpy works row major
    u_pre = _rect_bivariate_spline(
        y_old, x_old, _spline_samples(u_old), y_int, x_int, 3, 3, backend
    )
    v_pre = _rect_bivariate_spline(
        y_old, x_old, _spline_samples(v_old), y_int, x_int, 3, 3, backend
    )

    if show_plots is None:
        show_plots = settings.show_all_plots
    if show_plots:
        _plots.compare_fields(
            "Interpolated displacement",
            (x_old, y_old, u_old, v_old),
            (x_int, y_int, u_pre, v_pre),
        )
        old_frame_a, old_frame_b = frame_a, frame_b

    # Image deformation has to occur in image coordinates
    # therefore we need to convert the results of the
    # previous pass which are stored in the physical units
    # and so y from the get_coordinates

    if backend is None:
        backend = getattr(settings, "backend", "auto")

    if settings.deformation_method == "symmetric":
        # this one is doing the image deformation (see above)
        # Keep both backends on the same f32 image values for exact parity.
        frame_a = np.asarray(frame_a, dtype=np.float32)
        frame_b = np.asarray(frame_b, dtype=np.float32)
        side_x, side_y, ut, vt = create_deformation_field(
            frame_a, x, y, u_pre, v_pre, return_meshgrid=False, backend=backend
        )
        half_ut = ut * 0.5
        half_vt = vt * 0.5
        frame_a = _deform_image(
            frame_a,
            side_y[:, None] - half_vt,
            side_x[None, :] - half_ut,
            order=settings.interpolation_order,
            backend=backend,
        )
        frame_b = _deform_image(
            frame_b,
            side_y[:, None] + half_vt,
            side_x[None, :] + half_ut,
            order=settings.interpolation_order,
            backend=backend,
        )
    elif settings.deformation_method == "second image":
        frame_b = deform_windows(
            frame_b,
            x,
            y,
            u_pre,
            -v_pre,
            interpolation_order=settings.interpolation_order,
            backend=backend,
        )
    else:
        raise ValueError("Deformation method is not valid.")

    if show_plots:
        if settings.deformation_method == "symmetric":
            _plots.difference("New A - old A", frame_a, old_frame_a)
        _plots.difference("New B - old B", frame_b, old_frame_b)

    # if do_sig2noise is True
    #     sig2noise_method = sig2noise_method
    # else:
    #     sig2noise_method = None

    # so we use here default circular not normalized correlation:
    # if we did not want to validate every step, remove the method
    # and save some time on cross-correlations
    # NOTE: use a local; never mutate the caller's settings object.
    if settings.sig2noise_validate is False:
        sig2noise_method = None
    else:
        sig2noise_method = settings.sig2noise_method

    u, v, s2n = extended_search_area_piv(
        frame_a,
        frame_b,
        window_size=window_size,
        overlap=overlap,
        width=settings.sig2noise_mask,
        subpixel_method=settings.subpixel_method,
        sig2noise_method=sig2noise_method,
        correlation_method=settings.correlation_method,
        normalized_correlation=settings.normalized_correlation,
        use_vectorized=settings.use_vectorized,
        backend=backend,
        precision=getattr(settings, "precision", "f64"),
    )

    # get_field_shape expects tuples for rectangular windows
    shapes = np.array(get_field_shape(frame_a.shape, window_size, overlap))
    u = u.reshape(shapes)
    v = v.reshape(shapes)
    s2n = s2n.reshape(shapes)

    u += u_pre
    v += v_pre

    # Apply the pair's exclusions before validation and neighborhood filtering.
    if image_mask is None:
        image_mask = _static_mask(settings, frame_a.shape)
    grid_mask = (
        np.zeros_like(u, dtype=bool)
        if image_mask is None
        else preprocess.prepare_mask_on_grid(x, y, image_mask)
    )

    u = np.ma.masked_array(u, mask=grid_mask)
    v = np.ma.masked_array(v, mask=grid_mask)

    # validate in the multi-pass by default
    flags = validation.typical_validation(u, v, s2n, settings, show_plots=show_plots)

    usable = ~grid_mask
    missing = (
        ~np.isfinite(np.ma.getdata(u)) | ~np.isfinite(np.ma.getdata(v))
    ) & usable
    flags = np.ma.masked_array(
        np.asarray(np.ma.filled(flags, False), dtype=bool) | missing,
        mask=grid_mask,
    )
    n_usable = np.count_nonzero(usable)
    n_invalid = np.count_nonzero(np.asarray(flags, dtype=bool) & usable)
    if n_usable and n_invalid == n_usable:
        raise ValueError(
            "Multi-pass validation invalidated every vector "
            f"({n_invalid}/{n_usable}); check correlation, sig2noise, "
            "and validation thresholds."
        )

    # we have to replace outliers
    u, v = filters.replace_outliers(
        u,
        v,
        flags,
        method=settings.filter_method,
        max_iter=settings.max_filter_iteration,
        kernel_size=settings.filter_kernel_size,
    )

    if show_plots:
        _plots.compare_fields(
            "After outlier replacement", (x, y, u_pre, v_pre), (x, y, u, v), show=True
        )

    if return_s2n:
        return x, y, u, v, grid_mask, flags, s2n
    return x, y, u, v, grid_mask, flags


def simple_multipass(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    settings: Optional["PIVSettings"] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute pixel displacements and validation flags on a multi-pass grid."""
    if settings is None:
        settings = PIVSettings(windowsizes=(64, 32), overlap=(32, 16), num_iterations=2)
    return PIVProcessor(settings).process(frame_a, frame_b)


def multigrid_windef(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    settings: Optional["PIVSettings"] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Multigrid (multi-pass) window deformation PIV evaluation on image arrays.

    Iteratively performs coarse-to-fine interrogation with window deformation,
    vector validation, and outlier replacement across grid resolutions.

    Parameters
    ----------
    frame_a : np.ndarray
        First image frame.
    frame_b : np.ndarray
        Second image frame.
    settings : Optional[PIVSettings], optional
        PIV configuration settings specifying window sizes, overlap,
        correlation backend ('scipy' or 'rust'), and validation parameters.

    Returns
    -------
    x, y : np.ndarray
        Grid coordinates.
    u, v : np.ndarray
        Velocity displacement components.
    flags : np.ndarray
        Boolean validation mask (0 = valid, 1 = invalid / interpolated).
    """
    return simple_multipass(frame_a, frame_b, settings)


# if __name__ == "__main__":
#     """ Run windef.py as a script:

#     python windef.py

#     """

#     settings = PIVSettings()
#     piv(settings)
