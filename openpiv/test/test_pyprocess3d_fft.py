import numpy as np
import pytest
from scipy.signal import correlate

from openpiv.pyprocess import get_field_shape
from openpiv.pyprocess3D import (
    correlate_windows,
    extended_search_area_piv3D,
    find_subpixel_peak_position,
    sig2noise_ratio,
)


def _scalar_reference_piv3d(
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
    field_shape = get_field_shape(frame_a.shape, search_area_size, overlap)
    u = np.zeros(field_shape)
    v = np.zeros(field_shape)
    w = np.zeros(field_shape)
    sig2noise = np.zeros(field_shape) if sig2noise_method is not None else None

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

    for k in range(field_shape[0]):
        for m in range(field_shape[1]):
            for l_idx in range(field_shape[2]):
                y = (
                    k * (window_size[0] - overlap[0])
                    + (search_area_size[0] - 1) / 2.0
                    + y_centering
                )
                x = (
                    m * (window_size[1] - overlap[1])
                    + (search_area_size[1] - 1) / 2.0
                    + x_centering
                )
                z = (
                    l_idx * (window_size[2] - overlap[2])
                    + (search_area_size[2] - 1) / 2.0
                    + z_centering
                )

                window_b = frame_b[
                    int(y - (search_area_size[0] - 1) / 2.0) : int(
                        y + (search_area_size[0] + 1) / 2.0
                    ),
                    int(x - (search_area_size[1] - 1) / 2.0) : int(
                        x + (search_area_size[1] + 1) / 2.0
                    ),
                    int(z - (search_area_size[2] - 1) / 2.0) : int(
                        z + (search_area_size[2] + 1) / 2.0
                    ),
                ]
                window_a = frame_a[
                    int(y - (window_size[0] - 1) / 2) : int(
                        y + (window_size[0] + 1) / 2
                    ),
                    int(x - (window_size[1] - 1) / 2) : int(
                        x + (window_size[1] + 1) / 2
                    ),
                    int(z - (window_size[2] - 1) / 2) : int(
                        z + (window_size[2] + 1) / 2
                    ),
                ]

                if np.any(window_a):
                    corr = correlate_windows(
                        window_a,
                        window_b,
                        correlation_method=correlation_method,
                        nfftx=nfftx,
                        nffty=nffty,
                        nfftz=nfftz,
                    )
                    row, col, z_pos = find_subpixel_peak_position(
                        corr, subpixel_method=subpixel_method
                    )
                    row -= (search_area_size[0] + window_size[0] - 1) // 2
                    col -= (search_area_size[1] + window_size[1] - 1) // 2
                    z_pos -= (search_area_size[2] + window_size[2] - 1) // 2
                    u[k, m, l_idx], v[k, m, l_idx], w[k, m, l_idx] = (
                        col,
                        -row,
                        -z_pos,
                    )
                    if sig2noise_method is not None:
                        sig2noise[k, m, l_idx] = sig2noise_ratio(
                            corr, sig2noise_method=sig2noise_method, width=width
                        )

    if sig2noise_method is not None:
        return u / dt[0], v / dt[1], w / dt[2], sig2noise
    return u / dt[0], v / dt[1], w / dt[2]


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
@pytest.mark.parametrize("extra_depth", [0, 1, 2])
@pytest.mark.parametrize("first_shape,second_shape", [
    ((3, 4, 5), (3, 4, 5)),
    ((4, 3, 4), (5, 4, 6)),
])
def test_correlation_preserves_fft_depth(dtype, extra_depth, first_shape,
                                         second_shape):
    rng = np.random.default_rng(0)
    first = rng.integers(0, 8, size=first_shape).astype(dtype)
    second = rng.integers(0, 8, size=second_shape).astype(dtype)
    original_first, original_second = first.copy(), second.copy()
    full_shape = np.array(first_shape) + second_shape - 1
    fft_depth = int(full_shape[2] + extra_depth)

    actual = correlate_windows(first, second, nffty=int(full_shape[1] + 2),
                               nfftz=fft_depth)

    reference = correlate(first - first.mean(), second - second.mean(),
                          mode="full", method="direct")
    expected_shape = (full_shape[0] + 1, full_shape[1] + 1,
                      min(full_shape[2] + 1, fft_depth))
    expected = np.zeros(expected_shape)
    expected[tuple(slice(0, n) for n in full_shape)] = reference
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    np.testing.assert_array_equal(first, original_first)
    np.testing.assert_array_equal(second, original_second)


@pytest.mark.parametrize("fft_depth", [15, 17, 19])
@pytest.mark.parametrize("dt", [(1., 1., 1.), (.5, .25, .75)])
def test_stationary_volume_with_odd_fft_depth(fft_depth, dt):
    frame = np.random.default_rng(0).integers(0, 256, size=(16, 16, 16))
    original = frame.copy()

    velocity = extended_search_area_piv3D(
        frame, frame, window_size=(8, 8, 8), search_area_size=(8, 8, 8),
        nfftz=fft_depth, dt=dt,
    )

    np.testing.assert_allclose(velocity, 0., atol=1e-10)
    np.testing.assert_array_equal(frame, original)


@pytest.mark.parametrize(
    "shape,window_size,search_area_size,overlap",
    [
        ((25, 29, 23), (6, 8, 5), (9, 11, 8), (2, 3, 1)),
        ((20, 22, 18), (6, 6, 6), (10, 10, 10), (2, 2, 2)),
        ((20, 22, 18), (6, 6, 6), (9, 9, 9), (1, 2, 3)),
    ],
)
@pytest.mark.parametrize("subpixel_method", ["gaussian", "parabolic", "centroid"])
def test_batched_piv3d_noncubic_centering_and_subpixel_parity(
    shape, window_size, search_area_size, overlap, subpixel_method
):
    rng = np.random.default_rng(42)
    frame_a = rng.normal(loc=50.0, scale=15.0, size=shape)
    frame_b = np.roll(frame_a, shift=(1, -1, 1), axis=(0, 1, 2))
    dt = (0.5, 1.25, 2.0)

    actual = extended_search_area_piv3D(
        frame_a,
        frame_b,
        window_size=window_size,
        overlap=overlap,
        dt=dt,
        search_area_size=search_area_size,
        subpixel_method=subpixel_method,
    )
    expected = _scalar_reference_piv3d(
        frame_a,
        frame_b,
        window_size=window_size,
        overlap=overlap,
        dt=dt,
        search_area_size=search_area_size,
        subpixel_method=subpixel_method,
    )

    for act_arr, exp_arr in zip(actual, expected):
        np.testing.assert_allclose(act_arr, exp_arr, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("sig2noise_method,width", [
    (None, 2),
    ("peak2peak", 1),
    ("peak2peak", 2),
    ("peak2mean", 2),
])
def test_batched_piv3d_zero_windows_and_sig2noise_parity(sig2noise_method, width):
    rng = np.random.default_rng(7)
    frame_a = rng.uniform(1.0, 10.0, size=(18, 18, 18))
    frame_b = np.roll(frame_a, shift=(1, 1, -1), axis=(0, 1, 2))
    # Zero out the first interrogation window block completely (accounting for centering)
    frame_a[:10, :10, :10] = 0.0

    actual = extended_search_area_piv3D(
        frame_a,
        frame_b,
        window_size=(6, 6, 6),
        overlap=(0, 0, 0),
        search_area_size=(8, 8, 8),
        sig2noise_method=sig2noise_method,
        width=width,
    )
    expected = _scalar_reference_piv3d(
        frame_a,
        frame_b,
        window_size=(6, 6, 6),
        overlap=(0, 0, 0),
        search_area_size=(8, 8, 8),
        sig2noise_method=sig2noise_method,
        width=width,
    )

    assert len(actual) == len(expected)
    for act_arr, exp_arr in zip(actual, expected):
        np.testing.assert_allclose(act_arr, exp_arr, rtol=1e-12, atol=1e-12)
        assert act_arr[0, 0, 0] == 0.0


def test_batched_piv3d_all_zero_volume():
    frame_a = np.zeros((16, 16, 16), dtype=np.float64)
    frame_b = np.ones((16, 16, 16), dtype=np.float64)

    u, v, w, s2n = extended_search_area_piv3D(
        frame_a,
        frame_b,
        window_size=(8, 8, 8),
        overlap=(0, 0, 0),
        search_area_size=(8, 8, 8),
        sig2noise_method="peak2peak",
    )
    for arr in (u, v, w, s2n):
        np.testing.assert_array_equal(arr, 0.0)


@pytest.mark.parametrize("dtype", [np.int16, np.float32, np.float64])
@pytest.mark.parametrize(
    "nfft_overrides",
    [
        (None, None, None),
        (17, 19, 15),
        (32, 24, 20),
    ],
)
def test_batched_piv3d_dtypes_and_nfft_overrides_parity(dtype, nfft_overrides):
    rng = np.random.default_rng(123)
    if np.issubdtype(dtype, np.integer):
        frame_a = rng.integers(10, 200, size=(18, 20, 16), dtype=dtype)
    else:
        frame_a = (rng.random((18, 20, 16)) * 100.0 + 25.0).astype(dtype)
    frame_b = np.roll(frame_a, shift=(0, 2, -1), axis=(0, 1, 2))

    nfftx, nffty, nfftz = nfft_overrides
    actual = extended_search_area_piv3D(
        frame_a,
        frame_b,
        window_size=(6, 7, 5),
        overlap=(1, 2, 1),
        search_area_size=(8, 9, 7),
        nfftx=nfftx,
        nffty=nffty,
        nfftz=nfftz,
        sig2noise_method="peak2mean",
    )
    expected = _scalar_reference_piv3d(
        frame_a,
        frame_b,
        window_size=(6, 7, 5),
        overlap=(1, 2, 1),
        search_area_size=(8, 9, 7),
        nfftx=nfftx,
        nffty=nffty,
        nfftz=nfftz,
        sig2noise_method="peak2mean",
    )

    tol = 1e-5 if dtype == np.float32 else 1e-12
    for act_arr, exp_arr in zip(actual, expected):
        np.testing.assert_allclose(act_arr, exp_arr, rtol=tol, atol=tol)


def test_batched_piv3d_gaussian_negative_neighbor_fallback_and_upper_edge():
    # Sharp impulse near border / anti-correlated region triggers negative neighbors
    # in correlation map -> gaussian must fall back to centroid identically to scalar.
    rng = np.random.default_rng(99)
    frame_a = rng.normal(0.0, 1.0, size=(16, 16, 16))
    frame_b = -frame_a.copy()
    # Add a single positive peak at the corner of one window
    frame_a[2, 2, 2] = 50.0
    frame_b[7, 7, 7] = 50.0

    actual = extended_search_area_piv3D(
        frame_a,
        frame_b,
        window_size=(8, 8, 8),
        overlap=(0, 0, 0),
        search_area_size=(8, 8, 8),
        subpixel_method="gaussian",
    )
    expected = _scalar_reference_piv3d(
        frame_a,
        frame_b,
        window_size=(8, 8, 8),
        overlap=(0, 0, 0),
        search_area_size=(8, 8, 8),
        subpixel_method="gaussian",
    )

    for act_arr, exp_arr in zip(actual, expected):
        np.testing.assert_allclose(act_arr, exp_arr, rtol=1e-12, atol=1e-12)
