"""Check the numerical and display boundaries of the public PIV workflows."""

from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest

from openpiv import piv, tools, validation, windef


@pytest.fixture
def images():
    first = np.random.default_rng(12).integers(0, 256, (192, 192), dtype=np.uint8)
    return first, np.roll(first, (2, 3), axis=(0, 1))


@pytest.mark.parametrize("passes", [1, 2])
def test_array_processor_ignores_batch_output_settings(
    images, passes, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    settings = windef.Settings(num_iterations=passes, save_path=tmp_path)
    processor = windef.PIVProcessor(settings)
    expected = processor.process(*images)
    settings.show_all_plots = settings.show_plot = settings.save_plot = True
    with (
        patch.object(plt, "figure", side_effect=AssertionError("unexpected figure")),
        patch.object(tools, "imread", side_effect=AssertionError("unexpected read")),
        patch.object(tools, "save", side_effect=AssertionError("unexpected write")),
    ):
        actual = processor.process(*images)
    assert settings.show_all_plots and settings.show_plot and settings.save_plot
    assert not list(tmp_path.iterdir())
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("show, save", [(False, True), (True, False), (True, True)])
def test_batch_display_uses_memory_and_respects_show(tmp_path, show, save):
    settings = windef.Settings(save_path=tmp_path, num_iterations=1)
    baseline = windef.piv(settings)
    settings.show_plot, settings.save_plot = show, save
    existing = plt.figure()
    with (
        patch.object(np, "loadtxt", side_effect=AssertionError("reread output")),
        patch.object(plt, "show") as display,
    ):
        run = windef.piv(settings)
    assert display.call_count == int(show)
    assert (run / "field_A0000.png").exists() == save
    assert (run / "field_A0000.txt").read_bytes() == (
        baseline / "field_A0000.txt"
    ).read_bytes()
    assert plt.fignum_exists(existing.number)
    if not show:
        assert plt.get_fignums() == [existing.number]


def test_batch_diagnostics_preserve_masked_results(tmp_path):
    settings = windef.Settings(
        save_path=tmp_path, num_iterations=2, dt=2, scaling_factor=4
    )
    a = tools.imread(settings.filepath_images / settings.frame_pattern_a)
    b = tools.imread(settings.filepath_images / settings.frame_pattern_b)
    settings.static_mask = np.zeros_like(a, dtype=bool)
    settings.static_mask[:64, :64] = True
    original_mask = settings.static_mask.copy()
    x, y, u, v, flags = windef.PIVProcessor(settings).process(a, b)
    settings.show_all_plots = True
    with patch.object(plt, "show") as display:
        run = windef.piv(settings)
    assert display.called
    field = np.loadtxt(run / "field_A0000.txt")
    assert field[:, 5].any() and not field[:, 5].all()
    for column, values in enumerate((x / 4, y / 4, u / 8, v / 8, flags)):
        np.testing.assert_allclose(
            field[:, column], np.ma.getdata(values).ravel(), rtol=6e-5, atol=1e-8
        )
    np.testing.assert_array_equal(settings.static_mask, original_mask)


@pytest.mark.parametrize("shortcut", [piv.simple_piv, piv.process_pair])
def test_shortcut_plotting_preserves_output(images, shortcut):
    originals = [frame.copy() for frame in images]
    expected = shortcut(*images, plot=False, validation_method=None)
    with patch.object(plt, "show") as display:
        actual = shortcut(*images, plot=True, validation_method=None)
    display.assert_called_once()
    for a, b in zip(actual + images, (*expected, *originals), strict=True):
        np.testing.assert_array_equal(a, b)


def test_readonly_plot_inputs():
    x, y = np.meshgrid(np.arange(3), np.arange(3))
    values = (x, y, x + 1, y + 1, x == 1, y == 1)
    for array in values:
        array.setflags(write=False)
    tools.display_vector_field_from_arrays(*values)


def test_file_plot_one_vector_can_be_drawn_without_show(tmp_path):
    path = tmp_path / "field.txt"
    path.write_text("1 2 3 4 0 0\n", encoding="utf-8")
    with patch.object(plt, "show") as display:
        fig, ax = tools.display_vector_field(path, show=False, show_invalid=False)
    display.assert_not_called()
    np.testing.assert_array_equal(ax.collections[0].U, [3])
    np.testing.assert_array_equal(ax.collections[0].V, [4])
    plt.close(fig)


def test_component_masks_are_independent():
    x, y = np.meshgrid(np.arange(2), np.arange(2))
    u = np.ma.masked_array(x + 1, mask=x == 1)
    v = y + 1
    original = u.copy()
    fig, ax = tools.display_vector_field_from_arrays(x, y, u, v, None, None, show=False)
    np.testing.assert_array_equal(ax.collections[0].U, [1, 0, 1, 0])
    np.testing.assert_array_equal(ax.collections[0].V, [1, 1, 2, 2])
    np.testing.assert_array_equal(u.data, original.data)
    np.testing.assert_array_equal(u.mask, original.mask)
    plt.close(fig)


@pytest.mark.parametrize("show", [False, True])
def test_failed_save_releases_batch_figure(tmp_path, show):
    existing = plt.figure()
    settings = windef.Settings(
        save_path=tmp_path, num_iterations=1, save_plot=True, show_plot=show
    )
    with patch("matplotlib.figure.Figure.savefig", side_effect=OSError("save failed")):
        with pytest.raises(OSError, match="save failed"):
            windef.piv(settings)
    assert plt.get_fignums() == [existing.number]


@pytest.mark.parametrize("show", [False, True])
def test_signal_to_noise_flags_preserve_masked_data(show):
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    velocity = np.ma.array(np.zeros(mask.shape), mask=mask)
    s2n = np.full(mask.shape, 2.0)
    s2n[1, 1] = s2n[2, 2] = 0.0
    with patch.object(plt, "show") as display:
        flags = validation.typical_validation(
            velocity, velocity, s2n, windef.Settings(), show_plots=show
        )
    assert display.called == show
    np.testing.assert_array_equal(np.ma.getmaskarray(flags), mask)
    # The file writer stores the underlying flags separately from the mask.
    expected = np.zeros_like(mask)
    expected[1, 1] = True
    np.testing.assert_array_equal(np.ma.getdata(flags), expected)


def test_image_diagnostics_draw_downward_motion_consistently(images, tmp_path):
    """A positive row displacement must point down on every image grid."""
    from matplotlib.quiver import Quiver

    a, _ = images
    b = np.roll(a, 2, axis=0)
    settings = windef.Settings(
        save_path=tmp_path, num_iterations=2, show_all_plots=True
    )
    with patch.object(windef, "prepare_images", return_value=(a, b, None)):
        windef.piv(settings)

    comparisons = 0
    for number in plt.get_fignums():
        fig = plt.figure(number)
        for ax in fig.axes:
            fields = [artist for artist in ax.collections if isinstance(artist, Quiver)]
            if not fields:
                continue
            comparisons += len(fields) == 2
            fig.canvas.draw()
            assert ax.yaxis_inverted()
            for arrows in fields:
                # Quiver paths are relative to the arrow tail in display coordinates.
                vertical = arrows.get_paths()[0].vertices[:, 1]
                assert vertical.min() < -abs(vertical.max()), ax.get_title()
    assert comparisons == 2  # interpolation and outlier replacement


def test_diagnostic_histogram_ignores_nonfinite_values():
    velocity = np.ones((4, 4))
    s2n = np.full_like(velocity, 2.0)
    s2n[0] = [0.1, np.inf, np.nan, 0.0]
    settings = windef.Settings()
    expected = validation.typical_validation(velocity, velocity, s2n, settings)
    actual = validation.typical_validation(
        velocity, velocity, s2n, settings, show_plots=True
    )
    np.testing.assert_array_equal(actual, expected)
