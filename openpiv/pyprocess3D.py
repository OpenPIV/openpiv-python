import numpy as np
import numpy.lib.stride_tricks
from numpy import ma
from scipy.fft import irfftn, rfftn

from openpiv.pyprocess import find_first_peak, get_field_shape

"""This module contains a pure python implementation of the basic
cross-correlation algorithm for PIV image processing."""

__licence_ = """
Copyright (C) 2011  www.openpiv.net

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""


def get_coordinates(image_size, search_area_size, window_size, overlap):
    """Compute the x, y coordinates of the centers of the interrogation windows.

    Parameters
    ----------
    image_size: two elements tuple
        a three dimensional tuple for the pixel size of the image

    window_size: tuple
        the size of the interrogation window.

    search_area_size: tuple
        the size of the search area window.

    overlap: tuple
        the number of pixel by which two adjacent interrogation
        windows overlap.


    Returns
    -------
    x : 23 np.ndarray
        a three dimensional array containing the x coordinates of the
        interrogation window centers, in pixels.

    y : 23 np.ndarray
        a three dimensional array containing the y coordinates of the
        interrogation window centers, in pixels.

    z : 23 np.ndarray
        a three dimensional array containing the y coordinates of the
        interrogation window centers, in pixels.

    """

    # get shape of the resulting flow field
    field_shape = get_field_shape(image_size, search_area_size, overlap)

    # compute grid coordinates of the search area centers
    x = (
        np.arange(field_shape[1]) * (window_size[1] - overlap[1])
        + (search_area_size[1] - 1) / 2.0
    )
    y = (
        np.arange(field_shape[0]) * (window_size[0] - overlap[0])
        + (search_area_size[0] - 1) / 2.0
    )
    z = (
        np.arange(field_shape[2]) * (window_size[2] - overlap[2])
        + (search_area_size[2] - 1) / 2.0
    )

    # moving coordinates further to the center, so that the points at the extreme left/right or top/bottom
    # have the same distance to the window edges. For simplicity only integer movements are allowed.
    x += (
        image_size[1]
        - 1
        - (
            (field_shape[1] - 1) * (window_size[1] - overlap[1])
            + (search_area_size[1] - 1)
        )
    ) // 2
    y += (
        image_size[0]
        - 1
        - (
            (field_shape[0] - 1) * (window_size[0] - overlap[0])
            + (search_area_size[0] - 1)
        )
    ) // 2
    z += (
        image_size[2]
        - 1
        - (
            (field_shape[2] - 1) * (window_size[2] - overlap[2])
            + (search_area_size[2] - 1)
        )
    ) // 2

    return np.meshgrid(x, y, z)


def find_second_peak_3D(corr, i=None, j=None, z=None, width=2):
    """
    Find the value of the second largest peak.

    The second largest peak is the height of the peak in
    the region outside a 3x3 submatrix around the first
    correlation peak.

    Parameters
    ----------
    corr: np.ndarray
          the correlation map.

    i,j,z : ints
          row, column and layer location of the first peak.

    width : int
        the half size of the region around the first correlation
        peak to ignore for finding the second peak.

    Returns
    -------
    i : int
        the row index of the second correlation peak.

    j : int
        the column index of the second correlation peak.

    z : int
        the 3rd index of the second correlation peak.


    corr_max2 : int
        the value of the second correlation peak.

    """

    if i is None or j is None or z is None:
        (i, j, z), tmp = find_first_peak(corr)  # TODO: why tmp?

    # create a masked view of the corr
    tmp = corr.view(ma.MaskedArray)

    # set width x width square submatrix around the first correlation peak as masked.
    # Before check if we are not too close to the boundaries, otherwise we
    # have negative indices
    iini = max(0, i - width)
    ifin = min(i + width + 1, corr.shape[0])
    jini = max(0, j - width)
    jfin = min(j + width + 1, corr.shape[1])
    zini = max(0, z - width)
    zfin = min(z + width + 1, corr.shape[2])

    tmp[iini:ifin, jini:jfin, zini:zfin] = ma.masked
    (i, j, z), corr_max2 = find_first_peak(tmp)

    return (i, j, z), corr_max2


def find_subpixel_peak_position(corr, subpixel_method="gaussian"):
    """
    Find subpixel approximation of the correlation peak.

    This function returns a subpixels approximation of the correlation
    peak by using one of the several methods available. If requested,
    the function also returns the signal to noise ratio level evaluated
    from the correlation map.

    Parameters
    ----------
    corr : np.ndarray
        the correlation map.

    subpixel_method : string
         one of the following methods to estimate subpixel location of the peak:
         'centroid' [replaces default if correlation map is negative],
         'gaussian' [default if correlation map is positive],
         'parabolic'.

    Returns
    -------
    subp_peak_position : two elements tuple
        the fractional row and column indices for the sub-pixel
        approximation of the correlation peak.
    """

    # initialization
    # default_peak_position = (np.floor(corr.shape[0] / 2.), np.floor(corr.shape[1] / 2.))
    default_peak_position = (0, 0, 0)

    # the peak locations
    (peak1_i, peak1_j, peak1_z), dummy = find_first_peak(corr)

    try:
        # the peak and its neighbours: left, right, down, up
        c = corr[peak1_i, peak1_j, peak1_z]
        cl = corr[peak1_i - 1, peak1_j, peak1_z]
        cr = corr[peak1_i + 1, peak1_j, peak1_z]
        cd = corr[peak1_i, peak1_j - 1, peak1_z]
        cu = corr[peak1_i, peak1_j + 1, peak1_z]
        cf = corr[peak1_i, peak1_j, peak1_z - 1]
        cb = corr[peak1_i, peak1_j, peak1_z + 1]

        # gaussian fit
        if (
            np.any(np.array([c, cl, cr, cd, cu, cf, cb]) < 0)
            and subpixel_method == "gaussian"
        ):
            subpixel_method = "centroid"

        try:
            if subpixel_method == "centroid":
                subp_peak_position = (
                    ((peak1_i - 1) * cl + peak1_i * c + (peak1_i + 1) * cr)
                    / (cl + c + cr),
                    ((peak1_j - 1) * cd + peak1_j * c + (peak1_j + 1) * cu)
                    / (cd + c + cu),
                    ((peak1_z - 1) * cf + peak1_z * c + (peak1_z + 1) * cb)
                    / (cf + c + cb),
                )

            elif subpixel_method == "gaussian":
                with numpy.errstate(divide="ignore"):
                    subp_peak_position = (
                        peak1_i
                        + (
                            (np.log(cl) - np.log(cr))
                            / (2 * np.log(cl) - 4 * np.log(c) + 2 * np.log(cr))
                        ),
                        peak1_j
                        + (
                            (np.log(cd) - np.log(cu))
                            / (2 * np.log(cd) - 4 * np.log(c) + 2 * np.log(cu))
                        ),
                        peak1_z
                        + (
                            (np.log(cf) - np.log(cb))
                            / (2 * np.log(cf) - 4 * np.log(c) + 2 * np.log(cb))
                        ),
                    )

            elif subpixel_method == "parabolic":
                subp_peak_position = (
                    peak1_i + (cl - cr) / (2 * cl - 4 * c + 2 * cr),
                    peak1_j + (cd - cu) / (2 * cd - 4 * c + 2 * cu),
                    peak1_z + (cf - cb) / (2 * cf - 4 * c + 2 * cb),
                )
        except:
            subp_peak_position = default_peak_position

    except IndexError:
        subp_peak_position = default_peak_position  # TODO: is this a good idea??

    return np.array(subp_peak_position) - np.array(default_peak_position)


def sig2noise_ratio(corr, sig2noise_method="peak2peak", width=2):
    """
    Computes the signal to noise ratio from the correlation map.

    The signal to noise ratio is computed from the correlation map with
    one of two available method. It is a measure of the quality of the
    matching between to interogation windows.

    Parameters
    ----------
    corr : 2d np.ndarray
        the correlation map.

    sig2noise_method: string
        the method for evaluating the signal to noise ratio value from
        the correlation map. Can be `peak2peak`, `peak2mean` or None
        if no evaluation should be made.

    width : int, optional
        the half size of the region around the first
        correlation peak to ignore for finding the second
        peak. [default: 2]. Only used if ``sig2noise_method==peak2peak``.

    Returns
    -------
    sig2noise : float
        the signal to noise ratio from the correlation map.

    """

    # compute first peak position
    (peak1_i, peak1_j, peak1_z), corr_max1 = find_first_peak(corr)

    # now compute signal to noise ratio
    if sig2noise_method == "peak2peak":
        # find second peak height
        (peak1_i, peak1_j, peak1_z), corr_max2 = find_second_peak_3D(
            corr, peak1_i, peak1_j, peak1_z, width=width
        )

        # if it's an empty interrogation window
        # if the image is lacking particles, totally black it will correlate to very low value, but not zero
        # if the first peak is on the borders, the correlation map is also wrong
        if corr_max1 < 1e-3 or any(
            [
                x == 0 or x == corr.shape[i]
                for i, x in enumerate([peak1_i, peak1_j, peak1_z])
            ]
        ):
            return 0.0

    elif sig2noise_method == "peak2mean":
        # find mean of the correlation map
        corr_max2 = corr.mean()

    else:
        raise ValueError("wrong sig2noise_method")

    # avoid dividing by zero
    try:
        # zero second peak -> inf/undefined sig2noise; don't emit a warning
        with np.errstate(divide="ignore", invalid="ignore"):
            sig2noise = corr_max1 / corr_max2
    except ValueError:
        sig2noise = np.inf

    return sig2noise


def correlate_windows(
    window_a, window_b, correlation_method="fft", nfftx=None, nffty=None, nfftz=None
):
    """Compute correlation function between two interrogation windows.

    The correlation function can be computed by using the correlation
    theorem to speed up the computation.

    Parameters
    ----------
    window_a : 2d np.ndarray
        a two dimensions array for the first interrogation window,

    window_b : 2d np.ndarray
        a two dimensions array for the second interrogation window.

    correlation_method   : string
        one method is currently implemented: 'fft'.

    nfftx   : int
        the size of the 2D FFT in x-direction,
        [default: 2 x windows_a.shape[0] is recommended].

    nffty   : int
        the size of the 2D FFT in y-direction,
        [default: 2 x windows_a.shape[1] is recommended].

    nfftz   : int
        the size of the 2D FFT in z-direction,
        [default: 2 x windows_a.shape[2] is recommended].


    Returns
    -------
    corr : 3d np.ndarray
        a three dimensional array of the correlation function.

    Note that due to the wish to use 2^N windows for faster FFT
    we use a slightly different convention for the size of the
    correlation map. The theory says it is M+N-1, and the
    'direct' method gets this size out
    the FFT-based method returns M+N size out, where M is the window_size
    and N is the search_area_size
    It leads to inconsistency of the output
    """

    if correlation_method == "fft":
        window_b = np.conj(window_b[::-1, ::-1, ::-1])
        if nfftx is None:
            nfftx = nextpower2(window_b.shape[0] + window_a.shape[0])
        if nffty is None:
            nffty = nextpower2(window_b.shape[1] + window_a.shape[1])
        if nfftz is None:
            nfftz = nextpower2(window_b.shape[2] + window_a.shape[2])

        f2a = rfftn(normalize_intensity(window_a), s=(nfftx, nffty, nfftz))
        f2b = rfftn(normalize_intensity(window_b), s=(nfftx, nffty, nfftz))
        corr = irfftn(f2a * f2b, s=(nfftx, nffty, nfftz)).real
        corr = corr[
            : window_a.shape[0] + window_b.shape[0],
            : window_b.shape[1] + window_a.shape[1],
            : window_b.shape[2] + window_a.shape[2],
        ]
        return corr
    # elif correlation_method == 'direct':
    #     return convolve2d(normalize_intensity(window_a),
    #                       normalize_intensity(window_b[::-1, ::-1, ::-1]), 'full')
    else:
        raise ValueError("method is not implemented")


def normalize_intensity(window):
    """Normalize interrogation window by removing the mean value.

    Parameters
    ----------
    window :  2d np.ndarray
        the interrogation window array

    Returns
    -------
    window :  2d np.ndarray
        the interrogation window array, with mean value equal to zero.

    """
    return window - window.mean()


def nextpower2(i):
    """ Find 2^n that is equal to or greater than. """
    n = 1
    while n < i:
        n *= 2
    return n


def check_input(window_size, overlap, search_area_size, frame_a, frame_b):
    """ check the inputs for validity """
    # if isinstance(window_size, int):
    #     window_size = (window_size, window_size)
    # if isinstance(search_area_size, int):
    #     search_area_size = (search_area_size, search_area_size)

    search_area_size = [
        ws if x == 0 or x is None else x for x, ws in zip(search_area_size, window_size)
    ]

    if any((np.array(window_size) - np.array(overlap)) <= 0):
        raise ValueError("Overlap has to be smaller than the window_size")

    if any((np.array(search_area_size) - np.array(window_size)) < 0):
        raise ValueError("Search size cannot be smaller than the window_size")

    if any([ws > ims for ws, ims in zip(window_size, frame_a.shape)]):
        raise ValueError("window size cannot be larger than the image")

    if any([ims_a != ims_b for ims_a, ims_b in zip(frame_a.shape, frame_b.shape)]):
        raise ValueError("frame a and frame b have different sizes.")

    return window_size, overlap, search_area_size


def extended_search_area_piv3D(
    frame_a,
    frame_b,
    window_size,
    overlap=(0, 0, 0),
    dt=(1.0, 1.0, 1.0),
    search_area_size=None,
    correlation_method="fft",
    subpixel_method="gaussian",
    sig2noise_method=None,
    width=2,
    nfftx=None,
    nffty=None,
    nfftz=None,
):
    """Standard PIV cross-correlation algorithm, with an option for
    extended area search that increased dynamic range. The search region
    in the second frame is larger than the interrogation window size in the
    first frame.

    This is a pure python implementation of the standard PIV cross-correlation
    algorithm. It is a zero order displacement predictor, and no iterative
    process is performed.

    Parameters
    ----------
    frame_a : 3d np.ndarray
        an two dimensions array of integers containing grey levels of
        the first frame.

    frame_b : 3d np.ndarray
        an two dimensions array of integers containing grey levels of
        the second frame.

    window_size : tuple
        the size of the (square) interrogation window, [default: 32 pix].

    overlap : tuple
        the number of pixels by which two adjacent windows overlap
        [default: 16 pix].

    dt : tuple
        the time delay separating the two frames [default: 1.0].

    correlation_method : string
        only one method is currently implemented: 'fft'

    subpixel_method : string
         one of the following methods to estimate subpixel location of the peak:
         'centroid' [replaces default if correlation map is negative],
         'gaussian' [default if correlation map is positive],
         'parabolic'.

    sig2noise_method : string
        defines the method of signal-to-noise-ratio measure,
        ('peak2peak' or 'peak2mean'. If None, no measure is performed.)

    nfftx   : int
        the size of the 3D FFT in x-direction,
        [default: 2 x windows_a.shape[0] is recommended]

    nffty   : int
        the size of the 3D FFT in y-direction,
        [default: 2 x windows_a.shape[1] is recommended]

    nfftz   : int
        the size of the 3D FFT in z-direction,
        [default: 2 x windows_a.shape[2] is recommended]

    width : int
        the half size of the region around the first
        correlation peak to ignore for finding the second
        peak. [default: 2]. Only used if ``sig2noise_method==peak2peak``.

    search_area_size :  tuple
       the size of the interrogation window in the second frame,
       default is the same interrogation window size and it is a
       fallback to the simplest FFT based PIV


    Returns
    -------
    u : 3d np.ndarray
        a three dimensional array containing the u velocity component,
        in pixels/seconds.

    v : 3d np.ndarray
        a three dimensional array containing the v velocity component,
        in pixels/seconds.

    w : 3d np.ndarray
        a three dimensional array containing the w velocity component,
        in pixels/seconds.

    sig2noise : 3d np.ndarray, (optional: only if sig2noise_method is not None)
        a three dimensional array the signal to noise ratio for each
        window pair.

    """

    # checking if the input is correct
    window_size, overlap, search_area_size = check_input(
        window_size, overlap, search_area_size, frame_a, frame_b
    )

    # get field shape
    field_shape = get_field_shape(frame_a.shape, search_area_size, overlap)

    u = np.zeros(field_shape)
    v = np.zeros(field_shape)
    w = np.zeros(field_shape)

    # if we want sig2noise information, allocate memory
    if sig2noise_method is not None:
        sig2noise = np.zeros(field_shape)

    # shift for x and y coordinates of the search area windows so that the centers of search area windows have
    # the same distances to the image edge at all sides. For simplicity only shifts by integers are allowed
    x_centering = (
        frame_a.shape[1]
        - 1
        - (
            (field_shape[1] - 1) * (window_size[1] - overlap[1])
            + (search_area_size[1] - 1)
        )
    ) // 2
    y_centering = (
        frame_a.shape[0]
        - 1
        - (
            (field_shape[0] - 1) * (window_size[0] - overlap[0])
            + (search_area_size[0] - 1)
        )
    ) // 2
    z_centering = (
        frame_a.shape[2]
        - 1
        - (
            (field_shape[2] - 1) * (window_size[2] - overlap[2])
            + (search_area_size[2] - 1)
        )
    ) // 2

    # Extract zero-copy 6D views of all interrogation and search windows.
    # For odd (search_area_size - window_size), integer division matches int()
    # truncation in the scalar coordinate formulation.
    step = (
        window_size[0] - overlap[0],
        window_size[1] - overlap[1],
        window_size[2] - overlap[2],
    )
    offset = (
        (search_area_size[0] - window_size[0]) // 2,
        (search_area_size[1] - window_size[1]) // 2,
        (search_area_size[2] - window_size[2]) // 2,
    )

    fb_view = np.lib.stride_tricks.sliding_window_view(
        frame_b[y_centering:, x_centering:, z_centering:],
        tuple(search_area_size),
    )
    windows_b = fb_view[:: step[0], :: step[1], :: step[2]][
        : field_shape[0], : field_shape[1], : field_shape[2]
    ]

    fa_view = np.lib.stride_tricks.sliding_window_view(
        frame_a[
            y_centering + offset[0] :,
            x_centering + offset[1] :,
            z_centering + offset[2] :,
        ],
        tuple(window_size),
    )
    windows_a = fa_view[:: step[0], :: step[1], :: step[2]][
        : field_shape[0], : field_shape[1], : field_shape[2]
    ]

    # Skip all-zero interrogation windows, matching `if np.any(window_a):`
    mask = np.any(windows_a, axis=(-3, -2, -1))
    if not np.any(mask):
        if sig2noise_method is not None:
            return u / dt[0], v / dt[1], w / dt[2], sig2noise
        return u / dt[0], v / dt[1], w / dt[2]

    if correlation_method != "fft":
        raise ValueError("method is not implemented")
    if sig2noise_method is not None and sig2noise_method not in (
        "peak2peak",
        "peak2mean",
    ):
        raise ValueError("wrong sig2noise_method")

    active_a = windows_a[mask]
    active_b = windows_b[mask]
    n_active = active_a.shape[0]

    nfftx_eff = (
        nextpower2(search_area_size[0] + window_size[0]) if nfftx is None else nfftx
    )
    nffty_eff = (
        nextpower2(search_area_size[1] + window_size[1]) if nffty is None else nffty
    )
    nfftz_eff = (
        nextpower2(search_area_size[2] + window_size[2]) if nfftz is None else nfftz
    )
    fft_shape = (nfftx_eff, nffty_eff, nfftz_eff)

    c0 = min(nfftx_eff, window_size[0] + search_area_size[0])
    c1 = min(nffty_eff, window_size[1] + search_area_size[1])
    c2 = min(nfftz_eff, window_size[2] + search_area_size[2])

    # Cap transient correlation buffer memory at ~32 MB per chunk
    bytes_per_vol = max(1, nfftx_eff * nffty_eff * nfftz_eff * 8)
    target_bytes = 32 * 1024 * 1024
    batch_size = max(1, min(n_active, target_bytes // bytes_per_vol))

    u_active = np.zeros(n_active, dtype=np.float64)
    v_active = np.zeros(n_active, dtype=np.float64)
    w_active = np.zeros(n_active, dtype=np.float64)
    if sig2noise_method is not None:
        s2n_active = np.zeros(n_active, dtype=np.float64)

    center_row = (search_area_size[0] + window_size[0] - 1) // 2
    center_col = (search_area_size[1] + window_size[1] - 1) // 2
    center_z = (search_area_size[2] + window_size[2] - 1) // 2
    is_real_b = np.isrealobj(active_b)

    for start in range(0, n_active, batch_size):
        sl = slice(start, min(start + batch_size, n_active))
        a_chunk = active_a[sl]
        b_chunk = active_b[sl, ::-1, ::-1, ::-1]
        if not is_real_b:
            b_chunk = np.conj(b_chunk)

        a_norm = a_chunk - a_chunk.mean(axis=(-3, -2, -1), keepdims=True)
        b_norm = b_chunk - b_chunk.mean(axis=(-3, -2, -1), keepdims=True)

        fft_workers = (
            -1
            if (
                a_norm.shape[0] > 1
                and a_norm.shape[0] * bytes_per_vol >= 2 * 1024 * 1024
            )
            else 1
        )
        f2a = rfftn(a_norm, s=fft_shape, axes=(-3, -2, -1), workers=fft_workers)
        f2b = rfftn(b_norm, s=fft_shape, axes=(-3, -2, -1), workers=fft_workers)
        if f2a.dtype == f2b.dtype:
            f2a *= f2b
            prod = f2a
        else:
            prod = f2a * f2b
        corr_chunk = irfftn(
            prod, s=fft_shape, axes=(-3, -2, -1), workers=fft_workers
        )[:, :c0, :c1, :c2]

        batch_len = corr_chunk.shape[0]
        flat_idx = np.argmax(corr_chunk.reshape(batch_len, -1), axis=1)
        p_i, p_j, p_z = np.unravel_index(flat_idx, (c0, c1, c2))

        at_upper_edge = (p_i == c0 - 1) | (p_j == c1 - 1) | (p_z == c2 - 1)
        p_i_p1 = np.minimum(p_i + 1, c0 - 1)
        p_j_p1 = np.minimum(p_j + 1, c1 - 1)
        p_z_p1 = np.minimum(p_z + 1, c2 - 1)

        b_idx = np.arange(batch_len)
        c = corr_chunk[b_idx, p_i, p_j, p_z]
        cl = corr_chunk[b_idx, p_i - 1, p_j, p_z]
        cr = corr_chunk[b_idx, p_i_p1, p_j, p_z]
        cd = corr_chunk[b_idx, p_i, p_j - 1, p_z]
        cu = corr_chunk[b_idx, p_i, p_j_p1, p_z]
        cf = corr_chunk[b_idx, p_i, p_j, p_z - 1]
        cb = corr_chunk[b_idx, p_i, p_j, p_z_p1]

        row = np.zeros(batch_len, dtype=np.float64)
        col = np.zeros(batch_len, dtype=np.float64)
        z_pos = np.zeros(batch_len, dtype=np.float64)

        if subpixel_method == "gaussian":
            neg_mask = (
                (c < 0)
                | (cl < 0)
                | (cr < 0)
                | (cd < 0)
                | (cu < 0)
                | (cf < 0)
                | (cb < 0)
            )
            g_mask = (~at_upper_edge) & (~neg_mask)
            c_mask = (~at_upper_edge) & neg_mask

            if np.any(g_mask):
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_c = np.log(c[g_mask])
                    log_cl = np.log(cl[g_mask])
                    log_cr = np.log(cr[g_mask])
                    log_cd = np.log(cd[g_mask])
                    log_cu = np.log(cu[g_mask])
                    log_cf = np.log(cf[g_mask])
                    log_cb = np.log(cb[g_mask])
                    row[g_mask] = p_i[g_mask] + (log_cl - log_cr) / (
                        2 * log_cl - 4 * log_c + 2 * log_cr
                    )
                    col[g_mask] = p_j[g_mask] + (log_cd - log_cu) / (
                        2 * log_cd - 4 * log_c + 2 * log_cu
                    )
                    z_pos[g_mask] = p_z[g_mask] + (log_cf - log_cb) / (
                        2 * log_cf - 4 * log_c + 2 * log_cb
                    )

            if np.any(c_mask):
                with np.errstate(divide="ignore", invalid="ignore"):
                    row[c_mask] = (
                        (p_i[c_mask] - 1) * cl[c_mask]
                        + p_i[c_mask] * c[c_mask]
                        + (p_i[c_mask] + 1) * cr[c_mask]
                    ) / (cl[c_mask] + c[c_mask] + cr[c_mask])
                    col[c_mask] = (
                        (p_j[c_mask] - 1) * cd[c_mask]
                        + p_j[c_mask] * c[c_mask]
                        + (p_j[c_mask] + 1) * cu[c_mask]
                    ) / (cd[c_mask] + c[c_mask] + cu[c_mask])
                    z_pos[c_mask] = (
                        (p_z[c_mask] - 1) * cf[c_mask]
                        + p_z[c_mask] * c[c_mask]
                        + (p_z[c_mask] + 1) * cb[c_mask]
                    ) / (cf[c_mask] + c[c_mask] + cb[c_mask])

        elif subpixel_method == "centroid":
            valid = ~at_upper_edge
            if np.any(valid):
                with np.errstate(divide="ignore", invalid="ignore"):
                    row[valid] = (
                        (p_i[valid] - 1) * cl[valid]
                        + p_i[valid] * c[valid]
                        + (p_i[valid] + 1) * cr[valid]
                    ) / (cl[valid] + c[valid] + cr[valid])
                    col[valid] = (
                        (p_j[valid] - 1) * cd[valid]
                        + p_j[valid] * c[valid]
                        + (p_j[valid] + 1) * cu[valid]
                    ) / (cd[valid] + c[valid] + cu[valid])
                    z_pos[valid] = (
                        (p_z[valid] - 1) * cf[valid]
                        + p_z[valid] * c[valid]
                        + (p_z[valid] + 1) * cb[valid]
                    ) / (cf[valid] + c[valid] + cb[valid])

        elif subpixel_method == "parabolic":
            valid = ~at_upper_edge
            if np.any(valid):
                with np.errstate(divide="ignore", invalid="ignore"):
                    row[valid] = p_i[valid] + (cl[valid] - cr[valid]) / (
                        2 * cl[valid] - 4 * c[valid] + 2 * cr[valid]
                    )
                    col[valid] = p_j[valid] + (cd[valid] - cu[valid]) / (
                        2 * cd[valid] - 4 * c[valid] + 2 * cu[valid]
                    )
                    z_pos[valid] = p_z[valid] + (cf[valid] - cb[valid]) / (
                        2 * cf[valid] - 4 * c[valid] + 2 * cb[valid]
                    )

        row -= center_row
        col -= center_col
        z_pos -= center_z

        u_active[sl] = col
        v_active[sl] = -row
        w_active[sl] = -z_pos

        if sig2noise_method == "peak2mean":
            with np.errstate(divide="ignore", invalid="ignore"):
                s2n_active[sl] = c / corr_chunk.mean(axis=(-3, -2, -1))
        elif sig2noise_method == "peak2peak":
            for idx in range(batch_len):
                s2n_active[start + idx] = sig2noise_ratio(
                    corr_chunk[idx], sig2noise_method="peak2peak", width=width
                )

    u[mask] = u_active
    v[mask] = v_active
    w[mask] = w_active
    if sig2noise_method is not None:
        sig2noise[mask] = s2n_active

    # return output if user wanted sig2noise information
    if sig2noise_method is not None:
        return u / dt[0], v / dt[1], w / dt[2], sig2noise
    else:
        return u / dt[0], v / dt[1], w / dt[2]
