"""Tests for PIVSettings YAML loading and round trips."""

from pathlib import Path

import pytest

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
