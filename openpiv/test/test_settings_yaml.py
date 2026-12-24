"""Tests for PIVSettings YAML loading and round trips."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from openpiv import windef


def test_settings_yaml_roundtrip(tmp_path):
    settings = windef.Settings()
    path = tmp_path / "settings.yaml"
    settings.to_yaml(path)
    assert windef.Settings.from_yaml(path) == settings


def test_empty_yaml_uses_defaults(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("", encoding="utf-8")
    assert windef.Settings.from_yaml(path) == windef.Settings()


def test_yaml_loads_only_settings(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text(
        "windowsizes: [32, 16]\noverlap: [16, 8]\nnum_iterations: 2\n"
        "filepath_images: images\nsave_path: results\n"
        "unknown_option: 99\nto_yaml: invalid\n",
        encoding="utf-8",
    )
    settings = windef.Settings.from_yaml(path)
    assert tuple(settings.windowsizes) == (32, 16)
    assert tuple(settings.overlap) == (16, 8)
    assert settings.num_iterations == 2
    assert settings.filepath_images == Path("images")
    assert settings.save_path == Path("results")
    assert not hasattr(settings, "unknown_option")
    assert callable(settings.to_yaml)


@pytest.mark.parametrize(
    ("overlap", "message"),
    [
        ("[40, 8]", "must be smaller"),
        ("[32, 8]", "must be smaller"),
        ("[16]", "one overlap value"),
    ],
)
def test_yaml_validates_overlap(tmp_path, overlap, message):
    path = tmp_path / "settings.yaml"
    path.write_text(
        f"windowsizes: [32, 16]\noverlap: {overlap}\nnum_iterations: 2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        windef.Settings.from_yaml(path)


@pytest.mark.parametrize("document", ["- abc\n- def", "[]", "false", "42"])
def test_yaml_requires_mapping(tmp_path, document):
    path = tmp_path / "settings.yaml"
    path.write_text(document, encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        windef.Settings.from_yaml(path)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("dt", 0),
        ("scaling_factor", 0),
        ("dt", float("nan")),
        ("num_iterations", 4),
        ("num_iterations", 0),
        ("overlap", (32, -1, 8)),
        ("windowsizes", (64, 32, 0)),
        ("overlap", ((16, 64), 16, 8)),
        ("windowsizes", ((64, 32, 16), 32, 16)),
    ],
)
def test_batch_revalidates_edits_before_creating_results(tmp_path, name, value):
    settings = windef.Settings(save_path=tmp_path)
    setattr(settings, name, value)
    with pytest.raises(ValueError, match=name):
        windef.piv(settings)
    assert not list(tmp_path.iterdir())


def test_legacy_tuple_yaml_and_rectangular_windows(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text(
        "windowsizes: !!python/tuple [!!python/tuple [64, 32]]\n"
        "overlap: [[32, 16]]\nnum_iterations: 1\n",
        encoding="utf-8",
    )
    settings = windef.Settings.from_yaml(path)
    assert settings.windowsizes == ((64, 32),)
    settings.to_yaml(path)
    assert yaml.safe_load(path.read_text())["windowsizes"] == [[64, 32]]
    assert windef.Settings.from_yaml(path) == settings


def test_batch_logbook_and_mask_replay(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = windef.Settings(
        save_path=Path("results"), num_iterations=1, backend="scipy"
    )
    image = windef.tools.imread(settings.filepath_images / settings.frame_pattern_a)
    settings.static_mask = np.zeros_like(image, dtype=bool)
    settings.static_mask[:48, :48] = True
    first = windef.piv(settings)
    assert first == tmp_path / "results" / "OpenPIV_results_64_test1"
    assert settings.save_path == Path("results")
    original = (first / "field_A0000.txt").read_bytes()
    assert original
    metadata = yaml.safe_load((first / "run_metadata.yaml").read_text())
    assert metadata["backend_requested"] == metadata["backend_used"] == "scipy"
    assert metadata["status"] == "completed"
    assert metadata["openpiv_version"] and metadata["python_version"]
    assert metadata["execution_timestamp"].endswith("+00:00")

    monkeypatch.chdir(first.parent)
    restored = windef.Settings.from_yaml(first / "settings.yaml")
    np.testing.assert_array_equal(restored.static_mask, settings.static_mask)
    second = windef.piv(restored)
    assert second == first.with_name(first.name + "_2")
    assert (second / "field_A0000.txt").read_bytes() == original
    assert (first / "field_A0000.txt").read_bytes() == original
    assert (second / "settings.mask.npy").is_file()


def test_failed_batch_keeps_logbook(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("batch interrupted")

    monkeypatch.setattr(windef.Multiprocesser, "run", fail)
    with pytest.raises(RuntimeError, match="batch interrupted"):
        windef.piv(windef.Settings(save_path=tmp_path))
    (folder,) = tmp_path.iterdir()
    assert (folder / "settings.yaml").is_file()
    assert (
        yaml.safe_load((folder / "run_metadata.yaml").read_text())["status"] == "failed"
    )


@pytest.mark.parametrize(
    ("rust_available", "vectorized", "method", "backend", "precision"),
    [
        (False, True, "circular", "scipy", "input-dependent"),
        (True, True, "circular", "rust", "f64"),
        (True, False, "linear", "rust", "f64"),
        (True, False, "circular", "rust", "f32"),
    ],
)
def test_auto_fft_metadata(
    monkeypatch, rust_available, vectorized, method, backend, precision
):
    monkeypatch.setattr(windef.pyprocess, "HAS_RUST", rust_available)
    settings = windef.Settings(
        precision="f32", use_vectorized=vectorized, correlation_method=method
    )
    metadata = windef._run_metadata(settings)
    assert metadata["backend_requested"] == "auto"
    assert metadata["backend_used"] == backend
    assert metadata["precision_requested"] == "f32"
    assert metadata["fft_precision"] == precision


def test_mask_must_be_adjacent(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("static_mask: ../mask.npy", encoding="utf-8")
    with pytest.raises(ValueError, match="adjacent"):
        windef.Settings.from_yaml(path)
