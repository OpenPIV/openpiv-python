"""Run isolation, setup failures, and portable YAML mask files."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import yaml
from imageio.v3 import imwrite

from openpiv import windef


@pytest.mark.parametrize(
    "suffix", ["nested/name", r"nested\name", ".", "..", "C:label"]
)
@pytest.mark.parametrize("source", ["yaml", "python"])
def test_suffix_is_a_label(tmp_path, suffix, source):
    settings = windef.Settings(save_path=tmp_path)
    settings.save_folder_suffix = suffix
    with pytest.raises(ValueError, match="save_folder_suffix"):
        if source == "yaml":
            path = tmp_path / "settings.yaml"
            path.write_text(
                yaml.safe_dump({"save_folder_suffix": suffix}), encoding="utf-8"
            )
            windef.Settings.from_yaml(path)
        else:
            windef.piv(settings)
    assert not list(tmp_path.glob("OpenPIV_results*"))


def test_adjacent_mask_symlink_rejected(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("static_mask: settings.mask.npy", encoding="utf-8")
    target = tmp_path / "other.npy"
    np.save(target, np.ones((4, 4), dtype=bool))
    try:
        (tmp_path / "settings.mask.npy").symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Cannot create symlinks on this filesystem")
    with pytest.raises(ValueError, match="symlink"):
        windef.Settings.from_yaml(path)
    with pytest.raises(ValueError, match="symlink"):
        windef.Settings(static_mask=np.zeros((4, 4), dtype=bool)).to_yaml(
            tmp_path / "settings.yaml"
        )
    assert np.load(target, allow_pickle=False).all()


def test_missing_and_corrupt_mask(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("static_mask: settings.mask.npy", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        windef.Settings.from_yaml(path)
    (tmp_path / "settings.mask.npy").write_bytes(b"bad file")
    with pytest.raises(ValueError):
        windef.Settings.from_yaml(path)


def test_invalid_backend_does_not_reserve_directory(tmp_path):
    with pytest.raises(ValueError, match="Unknown backend"):
        windef.piv(windef.Settings(save_path=tmp_path, backend="invalid"))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["snapshot", "metadata", "both"])
def test_setup_failure_preserves_first_exception(tmp_path, monkeypatch, failure):
    original = Path.write_text

    def simulate(path, *args, **kwargs):
        if path.name == "settings.yaml" and failure != "metadata":
            raise OSError("snapshot")
        if path.name == "run_metadata.yaml" and (
            failure == "metadata" or (failure == "both" and path.exists())
        ):
            raise OSError("metadata")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", simulate)
    with pytest.raises(
        OSError, match="metadata" if failure == "metadata" else "snapshot"
    ) as exc:
        windef.piv(windef.Settings(save_path=tmp_path))
    assert str(exc.value) == ("metadata" if failure == "metadata" else "snapshot")
    if failure == "snapshot":
        (folder,) = tmp_path.iterdir()
        assert (
            yaml.safe_load((folder / "run_metadata.yaml").read_text())["status"]
            == "failed"
        )
    else:
        # The storage failure also prevents the failed status from being written.
        assert "Could not record failed status" in exc.value.__notes__[0]
        if failure == "metadata":
            assert not list(tmp_path.iterdir())


def test_mask_snapshot_failure_gets_failed_status(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("sidecar failed")

    monkeypatch.setattr(np, "save", fail)
    settings = windef.Settings(
        save_path=tmp_path, static_mask=np.ones((3, 3), dtype=bool)
    )
    with pytest.raises(OSError, match="sidecar failed"):
        windef.piv(settings)
    (folder,) = tmp_path.iterdir()
    assert (
        yaml.safe_load((folder / "run_metadata.yaml").read_text())["status"] == "failed"
    )


def test_snapshot_detaches_caller_mask(tmp_path, monkeypatch):
    settings = windef.Settings(save_path=tmp_path)
    settings.static_mask = np.zeros((6, 6), dtype=bool)

    def inspect(self, func, n_cpus, *, start_method):
        settings.static_mask[:] = True
        saved = windef.Settings.from_yaml(func.save_path / "settings.yaml")
        np.testing.assert_array_equal(saved.static_mask, func.settings.static_mask)
        assert not func.settings.static_mask.any()

    monkeypatch.setattr(windef.Multiprocesser, "run", inspect)
    windef.piv(settings)


def test_concurrent_batches_keep_distinct_fields(tmp_path):
    settings = windef.Settings(
        save_path=tmp_path, num_iterations=1, save_folder_suffix=""
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(windef.piv, [settings, settings])
    assert first != second
    assert (first / "field_A0000.txt").read_bytes() == (
        second / "field_A0000.txt"
    ).read_bytes()


def test_serial_parallel_replay(tmp_path):
    rng = np.random.default_rng(20)
    for i in range(2):
        a = rng.integers(0, 256, (192, 192), dtype=np.uint8)
        imwrite(tmp_path / f"{i}_a.png", a)
        imwrite(tmp_path / f"{i}_b.png", np.roll(a, i + 1, axis=1))
    settings = windef.Settings(
        filepath_images=tmp_path,
        frame_pattern_a="*_a.png",
        frame_pattern_b="*_b.png",
        save_path=tmp_path,
        num_iterations=2,
    )
    first = windef.piv(settings)
    repeat = windef.Settings.from_yaml(first / "settings.yaml")
    repeat.n_cpus = 2
    second = windef.piv(repeat)
    for i in range(2):
        name = f"field_A{i:04d}.txt"
        assert (first / name).read_bytes() == (second / name).read_bytes()
