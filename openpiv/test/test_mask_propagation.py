"""Verify image exclusions during each pass, independently of outlier flags."""

import numpy as np
import pytest

from openpiv import filters, windef


@pytest.fixture
def pair():
    a = np.random.default_rng(33).integers(0, 256, (192, 192), dtype=np.uint8)
    return a, np.roll(a, 2, axis=1)


@pytest.mark.parametrize("backend", ["scipy", "auto"])
@pytest.mark.parametrize(
    "passes, smooth, combined", [(2, False, False), (3, True, True)]
)
def test_masks_at_every_stage(
    pair, tmp_path, monkeypatch, backend, passes, smooth, combined
):
    a, b = pair
    static = np.zeros_like(a, dtype=bool)
    if combined:
        static[130:, 130:] = True
    dynamic = np.zeros_like(static)
    dynamic[:80, :80] = True
    only_a = dynamic.copy()
    only_a[130:, :32] = True
    images = iter(pair)
    masks = iter((only_a, dynamic))
    monkeypatch.setattr(windef.tools, "imread", lambda _: next(images))

    def detect(image, **kwargs):
        mask = next(masks)
        return np.where(mask, 0, image), mask

    monkeypatch.setattr(windef.preprocess, "dynamic_masking", detect)
    settings = windef.Settings(
        save_path=tmp_path,
        backend=backend,
        num_iterations=passes,
        static_mask=static if combined else None,
        dynamic_masking_method="intensity",
        smoothn=smooth,
        dt=2,
        scaling_factor=4,
    )
    expected = static | dynamic
    observed = {"validation": [], "replacement": []}

    def record(stage, function):
        def checked(u, v, *args, **kwargs):
            observed[stage].append(np.ma.getmaskarray(u).copy())
            np.testing.assert_array_equal(np.ma.getmaskarray(v), np.ma.getmaskarray(u))
            return function(u, v, *args, **kwargs)

        return checked

    monkeypatch.setattr(
        windef.validation,
        "typical_validation",
        record("validation", windef.validation.typical_validation),
    )
    monkeypatch.setattr(
        filters, "replace_outliers", record("replacement", filters.replace_outliers)
    )
    run = windef.piv(settings)
    for stage, grids in observed.items():
        assert len(grids) == passes
        for i, grid in enumerate(grids):
            step = settings.windowsizes[i] // 2
            np.testing.assert_array_equal(
                grid, expected[step::step, step::step], err_msg=f"{stage}, pass {i + 1}"
            )

    field = np.loadtxt(run / "field_A0000.txt")
    np.testing.assert_array_equal(field[:, 5], grids[-1].ravel())
    assert not field[field[:, 5] == 1, 2:4].any()
    # Replay the prepared images through the array API.
    results = windef.PIVProcessor(settings).process(
        np.where(only_a, 0, a), np.where(dynamic, 0, b), image_mask=dynamic
    )
    x, y, u, v, flags = results
    for velocity in (u, v):
        np.testing.assert_array_equal(np.ma.getmaskarray(velocity), grids[-1])
    for column, values in enumerate((x / 4, y / 4, u / 8, v / 8, flags)):
        np.testing.assert_allclose(
            field[:, column], np.ma.getdata(values).ravel(), rtol=6e-5, atol=1e-8
        )


@pytest.mark.parametrize("dtype", [bool, np.uint8, np.float64])
def test_pair_mask_is_local_and_not_mutated(pair, dtype):
    mask = np.zeros_like(pair[0], dtype=dtype)
    mask[:80, :80] = 1
    mask.setflags(write=False)
    processor = windef.PIVProcessor(
        windef.Settings(num_iterations=1, validation_first_pass=False)
    )
    _, _, u, v, flags = processor.process(*pair, image_mask=mask)
    for component in (u, v):
        np.testing.assert_array_equal(component.mask, mask[32::32, 32::32])
    assert not flags.any()
    assert processor.settings.static_mask is None
    assert not np.ma.is_masked(processor.process(*pair)[2])


def test_mask_shape_must_match_prepared_frames(pair):
    with pytest.raises(ValueError, match="shape"):
        windef.PIVProcessor().process(*pair, image_mask=np.zeros((192, 1)))


def test_masked_samples_do_not_contribute_to_replacements():
    data = np.ones((7, 7))
    data[3, 2] = 1e6
    u = np.ma.array(data, mask=data > 1)
    flags = np.zeros_like(data, dtype=bool)
    flags[3, 3] = True
    result, _ = filters.replace_outliers(u, u, flags, kernel_size=1)
    assert result[3, 3] == pytest.approx(1)
    assert result.mask[3, 2]


@pytest.mark.parametrize("cropped", [False, True])
def test_roi_mask_alignment(pair, monkeypatch, cropped):
    mask = np.zeros_like(pair[0], dtype=float)
    mask[42, 52] = 1
    settings = windef.Settings(
        roi=(10, 170, 20, 180),
        num_iterations=1,
        static_mask=mask[10:170, 20:180] if cropped else mask,
    )
    images = iter(pair)
    monkeypatch.setattr(windef.tools, "imread", lambda _: next(images))
    prepared = windef.prepare_images("a", "b", settings)
    _, _, u, _, _ = windef.PIVProcessor(settings).process(*prepared)
    assert u.mask.sum() == 1 and u.mask[0, 0]


def test_fully_masked_pair_has_no_measurements(pair):
    processor = windef.PIVProcessor(windef.Settings(num_iterations=2))
    _, _, u, v, _ = processor.process(*pair, image_mask=np.ones(pair[0].shape, bool))
    assert u.count() == v.count() == 0


def test_invalid_static_mask_shape(pair):
    settings = windef.Settings(static_mask=np.ones((1, 192), dtype=bool))
    with pytest.raises(ValueError, match="shape"):
        windef.PIVProcessor(settings).process(*pair)


@pytest.mark.parametrize("source", ["files", "arrays"])
def test_mask_cannot_broadcast_a_short_frame(pair, monkeypatch, source):
    a, b = pair
    frames = (a, b[:1])
    settings = windef.Settings(static_mask=np.zeros_like(a, bool), num_iterations=1)
    images = iter(frames)
    monkeypatch.setattr(windef.tools, "imread", lambda _: next(images))
    with pytest.raises(ValueError, match="same shape"):
        if source == "files":
            windef.prepare_images("a", "b", settings)
        else:
            windef.PIVProcessor(settings).process(*frames)


def test_all_usable_vectors_rejected(pair):
    mask = np.zeros_like(pair[0], bool)
    mask[16, 16] = True  # One excluded center on the 11 x 11 second grid.
    settings = windef.Settings(
        num_iterations=2, validation_first_pass=False, min_max_u_disp=(50, 60)
    )
    with pytest.raises(ValueError, match="120/120"):
        windef.PIVProcessor(settings).process(*pair, image_mask=mask)


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_integer_flags_replace_only_marked_vectors(dtype):
    data = np.arange(25, dtype=dtype).reshape(5, 5)
    original = data.copy()
    data[2, 2] = 99
    flags = np.zeros(data.shape, np.uint8)
    flags[2, 2] = 1
    result = filters.replace_outliers(data, -data, flags, w=2 * data, kernel_size=1)
    for component, scale in zip(result, (1, -1, 2)):
        np.testing.assert_allclose(component, scale * original)
    assert data[2, 2] == 99


@pytest.mark.parametrize("validate", [True, False])
def test_blank_processor_flags_missing_measurements(validate):
    blank = np.zeros((192, 192), dtype=np.uint8)
    settings = windef.Settings(
        num_iterations=1, use_vectorized=True, validation_first_pass=validate,
        sig2noise_validate=False, replace_vectors=False, smoothn=False,
    )
    _, _, _, _, flags = windef.PIVProcessor(settings).process(blank, blank)
    assert flags.all()


def test_mask_hole_preserves_uniform_predictor(pair, monkeypatch):
    settings = windef.Settings(num_iterations=2, sig2noise_validate=False)
    x, y = windef.get_rect_coordinates(pair[0].shape, 64, 32)
    mask = np.zeros_like(pair[0], bool)
    mask[80:112, 80:112] = True
    old = np.ma.array(np.full_like(x, 3.0), mask=mask[32::32, 32::32])
    old.data[old.mask] = 999

    def zero_residual(a, b, **kwargs):
        assert not a.any() and not b.any()
        return np.zeros((11, 11)), np.zeros((11, 11)), np.ones((11, 11))

    monkeypatch.setattr(windef, "extended_search_area_piv", zero_residual)
    blank = np.zeros_like(pair[0])
    _, _, u, v, grid, _ = windef.multipass_img_deform(
        blank, blank, 1, x, y, old, -old, settings, image_mask=mask
    )
    np.testing.assert_allclose(u.data[~grid], 3)
    np.testing.assert_allclose(v.data[~grid], -3)


def test_spline_samples_nearest_extension_and_edges():
    field = np.ma.array(
        np.array([[1.0, 2.0, 3.0], [4.0, 999.0, 6.0], [7.0, 8.0, 9.0]]),
        mask=[[False, False, False], [False, True, False], [False, False, False]],
    )
    out = windef._spline_samples(field)
    assert out[1, 1] in (2.0, 4.0, 6.0, 8.0)  # nearest valid, not 0.0 or 999.0
    assert out[0, 1] == 2.0 and out[2, 2] == 9.0
    unmasked = np.ma.array(np.arange(6.0).reshape(2, 3))
    np.testing.assert_array_equal(windef._spline_samples(unmasked), np.arange(6.0).reshape(2, 3))
    all_masked = np.ma.array(np.ones((2, 2)), mask=np.ones((2, 2), bool))
    np.testing.assert_array_equal(windef._spline_samples(all_masked), np.zeros((2, 2)))
    nonfinite = np.ma.array(np.array([[1.0, np.nan], [3.0, 4.0]]))
    assert windef._spline_samples(nonfinite)[0, 1] in (1.0, 3.0, 4.0)


def test_snapshot_file_rejects_symlink(tmp_path):
    target = tmp_path / "target.yaml"
    target.write_text("unchanged")
    link = tmp_path / "settings.yaml"
    link.symlink_to(target)
    from openpiv import settings as settings_io
    with pytest.raises(ValueError, match="symlink"):
        with settings_io._snapshot_file(link, "wb") as stream:
            stream.write(b"bad")
    assert target.read_text() == "unchanged"


def test_mask_hole_shear_predictor_stays_in_valid_range(pair, monkeypatch):
    # A shear (u varying with y) across an irregular hole must not be
    # dragged toward zero by masked samples filled with 0.0.
    settings = windef.Settings(num_iterations=2, sig2noise_validate=False)
    x, y = windef.get_rect_coordinates(pair[0].shape, 64, 32)
    mask = np.zeros_like(pair[0], bool)
    mask[80:112, 80:112] = True
    mask[88:96, 72:120] = True  # irregular protrusion
    valid_u = 0.05 * y  # 0 .. ~9.6 px, varies with row
    old = np.ma.array(valid_u, mask=mask[32::32, 32::32])
    old.data[old.mask] = 999.0

    def zero_residual(a, b, **kwargs):
        assert not a.any() and not b.any()
        return np.zeros((11, 11)), np.zeros((11, 11)), np.ones((11, 11))

    monkeypatch.setattr(windef, "extended_search_area_piv", zero_residual)
    blank = np.zeros_like(pair[0])
    _, _, u, _, grid, _ = windef.multipass_img_deform(
        blank, blank, 1, x, y, old, np.zeros_like(old), settings, image_mask=mask
    )
    usable = u.data[~grid]
    assert usable.min() >= valid_u.min() - 1e-6
    assert usable.max() <= valid_u.max() + 1e-6
    # Rows well below the hole must keep a clearly positive predictor.
    row_mask = np.zeros_like(grid)
    row_mask[4:, :] = True
    assert u.data[~grid & row_mask].min() >= 3.9
