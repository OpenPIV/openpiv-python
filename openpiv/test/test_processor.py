"""Public processor and compatibility entry points."""

import numpy as np
import pytest

from openpiv import windef


@pytest.fixture
def pair():
    a = np.random.default_rng(42).integers(0, 256, (192, 192), dtype=np.uint8)
    return a, np.roll(a, (2, 3), axis=(0, 1))


@pytest.mark.parametrize("passes", [1, 2])
@pytest.mark.parametrize("backend", ["scipy", "auto"])
def test_processor_passes(pair, passes, backend, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = windef.Settings(num_iterations=passes, backend=backend)
    processor = windef.PIVProcessor(settings)
    result = processor.process(*pair)
    x, y, u, v, flags = result
    size = 5 if passes == 1 else 11
    assert x.shape == y.shape == u.shape == v.shape == flags.shape == (size, size)
    assert flags.dtype == bool
    np.testing.assert_allclose([np.median(u), np.median(v)], [3, -2], atol=0.1)
    for entry in (windef.simple_multipass, windef.multigrid_windef):
        for actual, expected in zip(entry(*pair, settings), result, strict=True):
            np.testing.assert_allclose(actual, expected)
    assert not list(tmp_path.iterdir())


def test_processor_revalidates_settings(pair):
    processor = windef.PIVProcessor()
    processor.settings.num_iterations = 0
    with pytest.raises(ValueError, match="num_iterations"):
        processor.process(*pair)


@pytest.mark.parametrize("passes", [1, 2])
def test_processor_matches_batch(tmp_path, passes):
    settings = windef.Settings(
        save_path=tmp_path, num_iterations=passes, dt=2, scaling_factor=4
    )
    a, b, _ = windef.prepare_images(
        settings.filepath_images / settings.frame_pattern_a,
        settings.filepath_images / settings.frame_pattern_b,
        settings,
    )
    x, y, u, v, flags = windef.PIVProcessor(settings).process(a, b)
    directory = windef.piv(settings)
    field = np.loadtxt(directory / "field_A0000.txt")
    for column, expected in enumerate((x / 4, y / 4, u / 8, v / 8, flags)):
        np.testing.assert_allclose(
            field[:, column], expected.ravel(), rtol=6e-5, atol=1e-8
        )
