"""Tests for the structured PIVResult container and legacy tuple adapters."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import openpiv
from openpiv import PIVResult, piv, tools, windef


@pytest.fixture
def synthetic_result():
    x, y = np.meshgrid(np.array([16.0, 48.0, 80.0]), np.array([80.0, 48.0, 16.0]))
    u = np.array([[2.0, 4.0, 6.0], [1.0, 3.0, 5.0], [0.5, 1.5, 2.5]])
    v = np.array([[-1.0, -2.0, -3.0], [0.0, 1.0, 2.0], [2.0, 3.0, 4.0]])
    flags = np.zeros_like(u, dtype=bool)
    flags[0, 1] = True
    image_mask = np.zeros_like(u, dtype=bool)
    image_mask[2, 2] = True
    s2n = np.full_like(u, 2.5)
    s2n[0, 1] = 0.8
    return PIVResult(
        x=x,
        y=y,
        u=u,
        v=v,
        flags=flags,
        image_mask=image_mask,
        s2n=s2n,
        coordinates="physical",
        quantity="displacement",
        dt=2.0,
        scaling_factor=4.0,
        length_unit="pixels",
        time_unit="s",
        scaled=False,
        metadata={"source": "unit-test"},
    )


@pytest.fixture
def image_pair():
    a = np.random.default_rng(42).integers(0, 256, (192, 192), dtype=np.uint8)
    return a, np.roll(a, (2, 3), axis=(0, 1))


def test_top_level_and_module_exports():
    assert openpiv.PIVResult is PIVResult
    assert windef.PIVResult is PIVResult
    assert piv.PIVResult is PIVResult
    with pytest.raises(AttributeError):
        _ = openpiv.nonexistent_symbol


def test_validation_rejects_invalid_inputs():
    x = np.zeros((2, 3))
    y = np.zeros((2, 3))
    u = np.ones((2, 3))
    v = np.ones((2, 3))

    with pytest.raises(ValueError, match="2D array"):
        PIVResult(x=np.zeros(3), y=y, u=u, v=v)
    with pytest.raises(ValueError, match="y must be a 2D array"):
        PIVResult(x=x, y=np.zeros((3, 2)), u=u, v=v)
    with pytest.raises(ValueError, match="u must be a 2D array"):
        PIVResult(x=x, y=y, u=np.zeros((2, 2)), v=v)
    with pytest.raises(ValueError, match="flags must have shape"):
        PIVResult(x=x, y=y, u=u, v=v, flags=np.zeros((3, 3), dtype=bool))
    with pytest.raises(ValueError, match="image_mask must have shape"):
        PIVResult(x=x, y=y, u=u, v=v, image_mask=np.zeros(6, dtype=bool))
    with pytest.raises(ValueError, match="s2n must have shape"):
        PIVResult(x=x, y=y, u=u, v=v, s2n=np.zeros((1, 3)))
    with pytest.raises(ValueError, match="coordinates"):
        PIVResult(x=x, y=y, u=u, v=v, coordinates="cartesian")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="quantity"):
        PIVResult(x=x, y=y, u=u, v=v, quantity="acceleration")  # type: ignore[arg-type]

    for bad_number in (0, 0.0, np.nan, np.inf, -np.inf, True, False, "1.0"):
        with pytest.raises(ValueError, match="dt"):
            PIVResult(x=x, y=y, u=u, v=v, dt=bad_number)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="scaling_factor"):
            PIVResult(x=x, y=y, u=u, v=v, scaling_factor=bad_number)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="scaled"):
        PIVResult(x=x, y=y, u=u, v=v, scaled=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length_unit"):
        PIVResult(x=x, y=y, u=u, v=v, length_unit="")
    with pytest.raises(ValueError, match="time_unit"):
        PIVResult(x=x, y=y, u=u, v=v, time_unit="")


def test_masked_array_inputs_extract_image_mask_and_separate_flags():
    x, y = np.meshgrid(np.arange(3, dtype=float), np.arange(2, dtype=float))
    mask_u = np.array([[True, False, False], [False, False, False]])
    mask_v = np.array([[False, False, False], [False, False, True]])
    u = np.ma.array(np.ones((2, 3)), mask=mask_u)
    v = np.ma.array(np.full((2, 3), 2.0), mask=mask_v)
    flags_raw = np.array([[False, True, False], [False, False, False]])
    flags_ma = np.ma.array(flags_raw, mask=mask_u | mask_v)
    meta = {"k": 1}

    result = PIVResult(x=x, y=y, u=u, v=v, flags=flags_ma, metadata=meta)
    meta["k"] = 999

    assert result.shape == (2, 3)
    assert result.vector_unit == "pixels"
    assert result.metadata == {"k": 1}
    assert not isinstance(result.u, np.ma.MaskedArray)
    assert not isinstance(result.flags, np.ma.MaskedArray)
    np.testing.assert_array_equal(result.image_mask, mask_u | mask_v)
    np.testing.assert_array_equal(result.flags, flags_raw)

    expected_valid = np.array([[False, False, True], [True, True, False]])
    np.testing.assert_array_equal(result.valid, expected_valid)
    np.testing.assert_array_equal(result.masked_u.mask, mask_u | mask_v)
    np.testing.assert_array_equal(result.masked_v.mask, mask_u | mask_v)


def test_copy_is_independent(synthetic_result):
    cloned = synthetic_result.copy()
    cloned.u[0, 0] = -999.0
    cloned.flags[0, 0] = True
    cloned.image_mask[0, 0] = True
    cloned.s2n[0, 0] = -1.0
    cloned.metadata["source"] = "mutated"

    assert synthetic_result.u[0, 0] == 2.0
    assert not synthetic_result.flags[0, 0]
    assert not synthetic_result.image_mask[0, 0]
    assert synthetic_result.s2n[0, 0] == 2.5
    assert synthetic_result.metadata["source"] == "unit-test"


def test_velocity_displacement_conversions_and_guards(synthetic_result):
    u_orig = synthetic_result.u.copy()
    v_orig = synthetic_result.v.copy()

    vel = synthetic_result.to_velocity()
    assert vel.quantity == "velocity"
    assert vel.dt == 2.0
    assert vel.vector_unit == "pixels/s"
    np.testing.assert_allclose(vel.u, u_orig / 2.0)
    np.testing.assert_allclose(vel.v, v_orig / 2.0)
    np.testing.assert_array_equal(synthetic_result.u, u_orig)
    np.testing.assert_array_equal(synthetic_result.v, v_orig)

    # Idempotent with matching or omitted dt, rejects conflicting dt.
    same = vel.to_velocity(dt=2.0, time_unit="ms")
    assert same.vector_unit == "pixels/ms"
    np.testing.assert_array_equal(same.u, vel.u)
    with pytest.raises(ValueError, match="already in velocity units"):
        vel.to_velocity(dt=5.0)
    with pytest.raises(ValueError, match="time_unit"):
        vel.to_velocity(time_unit="")

    # Round-trip back to displacement and idempotence.
    disp = vel.to_displacement()
    assert disp.quantity == "displacement"
    assert disp.vector_unit == "pixels"
    np.testing.assert_allclose(disp.u, u_orig)
    np.testing.assert_allclose(disp.v, v_orig)
    np.testing.assert_allclose(disp.to_displacement().u, u_orig)


def test_scaling_conversions_and_guards(synthetic_result):
    x_orig = synthetic_result.x.copy()
    y_orig = synthetic_result.y.copy()
    u_orig = synthetic_result.u.copy()
    v_orig = synthetic_result.v.copy()

    scaled = synthetic_result.to_scaled()
    assert scaled.scaled is True
    assert scaled.scaling_factor == 4.0
    assert scaled.length_unit == "m"
    assert scaled.vector_unit == "m"
    np.testing.assert_allclose(scaled.x, x_orig / 4.0)
    np.testing.assert_allclose(scaled.y, y_orig / 4.0)
    np.testing.assert_allclose(scaled.u, u_orig / 4.0)
    np.testing.assert_allclose(scaled.v, v_orig / 4.0)
    np.testing.assert_array_equal(synthetic_result.x, x_orig)

    relabeled = scaled.to_scaled(scaling_factor=4.0, length_unit="mm")
    assert relabeled.length_unit == "mm"
    np.testing.assert_array_equal(relabeled.x, scaled.x)
    with pytest.raises(ValueError, match="already scaled"):
        scaled.to_scaled(scaling_factor=8.0)
    with pytest.raises(ValueError, match="length_unit"):
        scaled.to_scaled(length_unit="")

    pixels = scaled.to_pixels()
    assert pixels.scaled is False
    assert pixels.length_unit == "pixels"
    np.testing.assert_allclose(pixels.x, x_orig)
    np.testing.assert_allclose(pixels.y, y_orig)
    np.testing.assert_allclose(pixels.u, u_orig)
    np.testing.assert_allclose(pixels.v, v_orig)
    np.testing.assert_allclose(pixels.to_pixels().x, x_orig)


def test_coordinate_conversions_preserve_alignment_and_readonly_inputs(synthetic_result):
    for arr in (
        synthetic_result.x,
        synthetic_result.y,
        synthetic_result.u,
        synthetic_result.v,
    ):
        arr.setflags(write=False)

    image = synthetic_result.to_image_coordinates()
    assert image.coordinates == "image"
    np.testing.assert_array_equal(image.x, synthetic_result.x)
    np.testing.assert_array_equal(image.y, synthetic_result.y[::-1, :])
    np.testing.assert_array_equal(image.u, synthetic_result.u)
    np.testing.assert_array_equal(image.v, -synthetic_result.v)
    np.testing.assert_array_equal(image.flags, synthetic_result.flags)
    np.testing.assert_array_equal(image.image_mask, synthetic_result.image_mask)
    np.testing.assert_array_equal(image.s2n, synthetic_result.s2n)

    # Idempotent in image coordinates and exact round-trip back to physical.
    np.testing.assert_array_equal(image.to_image_coordinates().y, image.y)
    physical = image.to_physical_coordinates()
    assert physical.coordinates == "physical"
    np.testing.assert_array_equal(physical.x, synthetic_result.x)
    np.testing.assert_array_equal(physical.y, synthetic_result.y)
    np.testing.assert_array_equal(physical.u, synthetic_result.u)
    np.testing.assert_array_equal(physical.v, synthetic_result.v)
    np.testing.assert_array_equal(
        physical.to_physical_coordinates().v, synthetic_result.v
    )


def test_calibrated_combines_velocity_scaling_and_physical_coordinates(synthetic_result):
    image_disp = synthetic_result.to_image_coordinates()
    cal = image_disp.calibrated(length_unit="mm", time_unit="ms")
    assert cal.coordinates == "physical"
    assert cal.quantity == "velocity"
    assert cal.scaled is True
    assert cal.vector_unit == "mm/ms"
    np.testing.assert_allclose(cal.x, synthetic_result.x / 4.0)
    np.testing.assert_allclose(cal.y, synthetic_result.y / 4.0)
    np.testing.assert_allclose(cal.u, synthetic_result.u / 8.0)
    np.testing.assert_allclose(cal.v, synthetic_result.v / 8.0)


def test_tuple_adapters_and_errors(synthetic_result):
    four = synthetic_result.to_tuple(fifth=None)
    assert len(four) == 4
    np.testing.assert_array_equal(four[2], synthetic_result.u)

    x, y, u, v, flags = synthetic_result.to_processor_tuple()
    assert isinstance(u, np.ma.MaskedArray)
    assert isinstance(v, np.ma.MaskedArray)
    np.testing.assert_array_equal(u.mask, synthetic_result.image_mask)
    np.testing.assert_array_equal(v.mask, synthetic_result.image_mask)
    np.testing.assert_array_equal(flags, synthetic_result.flags)

    _, _, u_s, v_s, s2n = synthetic_result.to_simple_piv_tuple()
    assert not isinstance(u_s, np.ma.MaskedArray)
    assert not isinstance(v_s, np.ma.MaskedArray)
    np.testing.assert_array_equal(s2n, synthetic_result.s2n)

    _, _, _, _, mask_out = synthetic_result.to_tuple(fifth="image_mask")
    np.testing.assert_array_equal(mask_out, synthetic_result.image_mask)

    minimal = PIVResult(
        x=synthetic_result.x,
        y=synthetic_result.y,
        u=synthetic_result.u,
        v=synthetic_result.v,
    )
    _, _, u_min, _, flags_min = minimal.to_processor_tuple()
    assert not isinstance(u_min, np.ma.MaskedArray)
    assert flags_min.dtype == bool and not flags_min.any()
    _, _, _, _, mask_min = minimal.to_tuple(fifth="image_mask")
    assert mask_min.dtype == bool and not mask_min.any()

    with pytest.raises(ValueError, match="s2n is not available"):
        minimal.to_simple_piv_tuple()
    with pytest.raises(ValueError, match="fifth must be one of"):
        minimal.to_tuple(fifth="invalid")  # type: ignore[arg-type]


@pytest.mark.parametrize("passes", [1, 2])
@pytest.mark.parametrize("with_mask", [False, True])
def test_processor_process_result_matches_process_and_separates_fields(
    image_pair, passes, with_mask
):
    a, b = image_pair
    pair_mask = None
    if with_mask:
        pair_mask = np.zeros_like(a, dtype=bool)
        pair_mask[:64, :64] = True

    settings = windef.Settings(num_iterations=passes, dt=2.0, scaling_factor=4.0)
    processor = windef.PIVProcessor(settings)
    result = processor.process_result(a, b, image_mask=pair_mask)
    legacy = processor.process(a, b, image_mask=pair_mask)

    assert isinstance(result, PIVResult)
    assert result.coordinates == "physical"
    assert result.quantity == "displacement"
    assert result.scaled is False
    assert result.dt == 2.0
    assert result.scaling_factor == 4.0
    assert result.vector_unit == "pixels"
    assert result.flags is not None and result.flags.dtype == bool
    assert not isinstance(result.flags, np.ma.MaskedArray)
    assert result.s2n is not None and result.s2n.shape == result.shape

    if with_mask:
        assert result.image_mask is not None
        assert result.image_mask.dtype == bool
        assert result.image_mask.any() and not result.image_mask.all()
        assert not np.any(result.flags & result.image_mask)
        assert isinstance(legacy[2], np.ma.MaskedArray)
        np.testing.assert_array_equal(legacy[2].mask, result.image_mask)
    else:
        assert result.image_mask is None
        assert not isinstance(legacy[2], np.ma.MaskedArray)

    for actual, expected in zip(result.to_processor_tuple(), legacy, strict=True):
        np.testing.assert_array_equal(
            np.ma.getmaskarray(actual), np.ma.getmaskarray(expected)
        )
        np.testing.assert_array_equal(
            np.ma.getdata(actual), np.ma.getdata(expected)
        )


def test_processor_process_result_rectangular_and_no_s2n(image_pair):
    settings = windef.Settings(
        num_iterations=2,
        windowsizes=((64, 48), (32, 24)),
        overlap=((32, 24), (16, 12)),
        sig2noise_method=None,
        sig2noise_validate=False,
    )
    result = windef.PIVProcessor(settings).process_result(*image_pair)
    assert result.shape[0] != result.shape[1]
    assert result.s2n is not None and result.s2n.shape == result.shape
    assert result.flags is not None and result.flags.shape == result.shape
    np.testing.assert_allclose(
        [np.median(result.u), np.median(result.v)], [3.0, -2.0], atol=0.15
    )


@pytest.mark.parametrize("passes", [1, 2])
@pytest.mark.parametrize("with_static_mask", [False, True])
def test_processor_result_calibrated_save_matches_batch(
    tmp_path, passes, with_static_mask
):
    settings = windef.Settings(
        save_path=tmp_path, num_iterations=passes, dt=2.0, scaling_factor=4.0
    )
    a = tools.imread(settings.filepath_images / settings.frame_pattern_a)
    b = tools.imread(settings.filepath_images / settings.frame_pattern_b)
    if with_static_mask:
        settings.static_mask = np.zeros_like(a, dtype=bool)
        settings.static_mask[:64, :64] = True

    result = windef.PIVProcessor(settings).process_result(a, b)
    saved = tmp_path / "result_field.txt"
    result.calibrated().save(saved, fmt=settings.fmt)

    batch_dir = windef.piv(settings)
    batch_field = np.loadtxt(batch_dir / "field_A0000.txt")
    saved_field = np.loadtxt(saved)
    np.testing.assert_allclose(saved_field, batch_field, rtol=6e-5, atol=1e-8)

    fig, _ax = tools.display_vector_field(saved, show=False)
    plt.close(fig)


def test_save_zeros_masked_velocities(synthetic_result, tmp_path):
    out = tmp_path / "masked.txt"
    synthetic_result.save(out)
    loaded = np.loadtxt(out)
    mask_flat = synthetic_result.image_mask.ravel()
    assert np.all(loaded[mask_flat, 2:4] == 0.0)
    np.testing.assert_allclose(
        loaded[~mask_flat, 2], synthetic_result.u.ravel()[~mask_flat], rtol=1e-4
    )
    np.testing.assert_allclose(
        loaded[~mask_flat, 3], synthetic_result.v.ravel()[~mask_flat], rtol=1e-4
    )
    np.testing.assert_array_equal(loaded[:, 4], synthetic_result.flags.ravel())
    np.testing.assert_array_equal(loaded[:, 5], mask_flat)


def test_simple_piv_and_process_pair_return_result_parity(image_pair):
    simple_tuple = piv.simple_piv(*image_pair, dt=0.5, plot=False)
    simple_res = piv.simple_piv(*image_pair, dt=0.5, plot=False, return_result=True)
    assert isinstance(simple_res, PIVResult)
    assert simple_res.coordinates == "physical"
    assert simple_res.quantity == "velocity"
    assert simple_res.dt == 0.5
    assert simple_res.scaled is False
    assert simple_res.vector_unit == "pixels/s"
    assert simple_res.image_mask is None
    assert simple_res.flags is not None and simple_res.flags.dtype == bool
    assert simple_res.s2n is not None
    for actual, expected in zip(
        simple_res.to_simple_piv_tuple(), simple_tuple, strict=True
    ):
        np.testing.assert_array_equal(actual, expected)

    # Undoing dt recovers pixel displacement matching a dt=1.0 run.
    unit_res = piv.simple_piv(*image_pair, dt=1.0, plot=False, return_result=True)
    disp = simple_res.to_displacement()
    assert disp.quantity == "displacement"
    np.testing.assert_allclose(disp.u, unit_res.u, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(disp.v, unit_res.v, rtol=1e-12, atol=1e-12)

    pair_tuple = piv.process_pair(*image_pair, dt=0.5, plot=False)
    pair_res = piv.process_pair(*image_pair, dt=0.5, plot=False, return_result=True)
    assert isinstance(pair_res, PIVResult)
    assert pair_res.coordinates == "physical"
    assert pair_res.quantity == "velocity"
    assert pair_res.dt == 0.5
    assert pair_res.image_mask is None
    assert pair_res.flags is not None and pair_res.flags.dtype == bool
    assert pair_res.s2n is not None
    for actual, expected in zip(
        pair_res.to_process_pair_tuple(), pair_tuple, strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
