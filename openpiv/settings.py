import os
import pathlib
import stat
from contextlib import contextmanager
from dataclasses import dataclass, fields
from importlib.resources import files

import numpy as np
import yaml


class _SettingsLoader(yaml.SafeLoader):
    """Also read tuple tags written by older OpenPIV versions."""


_SettingsLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple", _SettingsLoader.construct_sequence
)


@contextmanager
def _snapshot_file(path, mode):
    """Check the opened file before reading or truncating a batch snapshot."""
    parent = path.parent.stat()
    directory = None
    flags = os.O_RDONLY if mode == "rb" else os.O_WRONLY | os.O_CREAT
    flags |= getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    if path.is_symlink():
        raise ValueError("Snapshot must not be a symlink.")
    try:
        if os.open in os.supports_dir_fd:
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            if not os.path.samestat(parent, os.fstat(directory)):
                raise ValueError("Snapshot directory changed.")
            fd = os.open(path.name, flags | os.O_NOFOLLOW, 0o666, dir_fd=directory)
        else:
            fd = os.open(path, flags, 0o666)
    finally:
        if directory is not None:
            os.close(directory)

    # No O_TRUNC. Check identity on platforms without directory handles too.
    with os.fdopen(fd, mode) as stream:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or not os.path.samestat(info, path.lstat())
            or not os.path.samestat(parent, path.parent.stat())
        ):
            raise ValueError("Snapshot must be a regular file without links.")
        if mode == "wb":
            stream.truncate(0)
        yield stream


def _write_yaml(path, data):
    encoded = yaml.safe_dump(data, sort_keys=False).encode("utf-8")
    with _snapshot_file(path, "wb") as stream:
        stream.write(encoded)


def _native_geometry(value):
    """Keep scalar and rectangular pixel counts portable across YAML and engines."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (tuple, list)):
        return tuple(_native_geometry(item) for item in value)
    return value


def _axes(value, name):
    if type(value) is int:
        return (value, value)
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(type(axis) is int for axis in value)
    ):
        return value
    raise ValueError(f"{name} must be an integer or a pair of integers.")


def _as_tuple(value):
    if isinstance(value, list):
        return tuple(_as_tuple(item) for item in value)
    return value


@dataclass
class PIVSettings:
    """All the PIV settings for the batch analysis with multi-processing and
    window deformation. Default settings are set at the initiation
    """

    # "Data related settings"
    # Folder with the images to process
    filepath_images: pathlib.Path | str = files("openpiv") / "data" / "test1"  # type: ignore
    # Folder for the outputs
    save_path: pathlib.Path = filepath_images.parent
    # Root name of the output Folder for Result Files
    save_folder_suffix: str = "test1"
    # Format and Image Sequence
    frame_pattern_a: str = "exp1_001_a.bmp"
    frame_pattern_b: str = "exp1_001_b.bmp"

    # "Region of interest"
    # (50,300,50,300) #Region of interest: (xmin,xmax,ymin,ymax) or 'full'
    # for full image
    roi: tuple[int, int, int, int] | str = "full"

    # "Image preprocessing"
    # Every image would be processed separately and the
    # average mask is applied to both A, B, but it's varying
    # for the frames sequence
    #: None for no masking
    #: 'edges', 'intensity', or 'combined' for dynamic masking
    dynamic_masking_method: str | None = None
    dynamic_masking_threshold: float = 0.005
    dynamic_masking_filter_size: int = 7

    # Static masking applied to all images, A,B
    static_mask: np.ndarray | None = None  # or a boolean matrix of image shape

    # "Processing Parameters"
    backend: str = "auto"  # Backend for PIV processing: 'auto', 'scipy', or 'rust'
    precision: str = (
        "f64"  # fused Rust correlation precision: 'f64' or 'f32' (f32 circular only)
    )
    correlation_method: str = "circular"  # ['circular', 'linear']
    normalized_correlation: bool = False

    # add the interroagtion window size for each pass.
    # For the moment, it should be a power of 2
    windowsizes: tuple[int | tuple[int, int], ...] = (64, 32, 16)

    # The overlap of the interroagtion window for each pass.
    overlap: tuple[int | tuple[int, int], ...] = (32, 16, 8)  # This is 50% overlap

    # Has to be a value with base two. In general window size/2 is a good
    # choice.

    num_iterations: int = len(windowsizes)  # select the number of PIV
    # passes

    # methode used for subpixel interpolation:
    # 'gaussian','centroid','parabolic'
    subpixel_method: str = "gaussian"
    # use vectorized sig2noise and subpixel approximation functions
    # (verified numerically equivalent to the scalar path on well-conditioned
    # windows, ~30% faster on a multipass pipeline; the scalar per-window loop
    # is still available by setting this to False)
    use_vectorized: bool = True
    # 'symmetric' or 'second image', 'symmetric' splits the deformation
    # both images, while 'second image' does only deform the second image.
    deformation_method: str = "symmetric"  # 'symmetric' or 'second image'
    # order of the image interpolation for the window deformation
    interpolation_order: int = 3
    scaling_factor: float = 1.0  # scaling factor pixel/meter
    dt: float = 1.0  # time between to frames (in seconds)

    # Signal to noise ratio:
    # we can decide to estimate it or not at every vector position
    # we can decided if we use it for validation or only store it for
    # later post-processing
    # plus we need some parameters for threshold validation and for the
    # calculations:

    sig2noise_method: str | None = "peak2mean"  # or "peak2peak" or "None"
    # select the width of the masked to masked out pixels next to the main
    # peak
    sig2noise_mask: int = 2
    # If extract_sig2noise::False the values in the signal to noise ratio
    # output column are set to NaN

    # "Validation based on the signal to noise ratio"
    # Note: only available when extract_sig2noise::True and only for the
    # last pass of the interrogation
    # Enable the signal to noise ratio validation. Options: True or False
    # sig2noise_validate: False  # This is time consuming
    # minmum signal to noise ratio that is need for a valid vector
    sig2noise_threshold: float = 1.0
    sig2noise_validate: bool = True  # when it's False we can save time by not
    # estimating sig2noise ratio at all, so we can set both sig2noise_method to None

    # "vector validation options"
    # choose if you want to do validation of the first pass: True or False
    validation_first_pass: bool = True
    # only effecting the first pass of the interrogation the following
    # passes
    # in the multipass will be validated

    # "Validation Parameters"
    # The validation is done at each iteration based on three filters.
    # The first filter is based on the min/max ranges. Observe that these
    # values are defined in
    # terms of minimum and maximum displacement in pixel/frames.
    min_max_u_disp: tuple = (-30, 30)
    min_max_v_disp: tuple = (-30, 30)
    # The second filter is based on the global STD threshold
    std_threshold: int = 10  # threshold of the std validation
    # The third filter is the median test: pick between normalized and regular
    median_normalized: bool = (
        False  # False = do regular median, True = do normalized median
    )
    median_threshold: int = 3  # threshold of the median validation
    median_size: int = 1  # defines the size of the local median
    # On the last iteration, an additional validation can be done based on
    # the S/N.

    # "Outlier replacement or Smoothing options"
    # Replacment options for vectors which are masked as invalid by the
    # validation
    # Choose: True or False
    replace_vectors: bool = True  # Enable the replacement.
    smoothn: bool = False  # Enables smoothing of the displacement field
    smoothn_p: float = 0.05  # This is a smoothing parameter
    # select a method to replace the outliers:
    # 'localmean', 'disk', 'distance'
    filter_method: str = "localmean"
    # maximum iterations performed to replace the outliers
    max_filter_iteration: int = 4
    filter_kernel_size: int = 2  # kernel size for the localmean method

    # "Output options"
    # Select if you want to save the plotted vectorfield: True or False
    save_plot: bool = False
    # Choose wether you want to see the vectorfield or not:True or False
    show_plot: bool = False
    scale_plot: int = 100  # select a value to scale the quiver plot of
    # the vectorfield run the script with the given settings

    show_all_plots: bool = False

    n_cpus: int = 1  # Number of CPU processes for multiprocessing batch evaluation
    invert: bool = False  # for the test_invert

    fmt: str = "%.4e"

    def __post_init__(self):
        self.validate()

    def validate(self):
        """Check pass geometry and physical scales, including after edits."""
        suffix = self.save_folder_suffix
        if (
            not isinstance(suffix, str)
            or suffix in (".", "..")
            or any(char in suffix for char in ("/", "\\", ":", "\0"))
        ):
            raise ValueError("save_folder_suffix must be a single folder label.")
        for name in ("dt", "scaling_factor"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or value == 0
            ):
                raise ValueError(f"{name} must be finite and nonzero.")
        if not isinstance(self.windowsizes, (tuple, list)) or not isinstance(
            self.overlap, (tuple, list)
        ):
            raise ValueError("windowsizes and overlap must be sequences.")
        self.windowsizes = _native_geometry(self.windowsizes)
        self.overlap = _native_geometry(self.overlap)
        self.num_iterations = _native_geometry(self.num_iterations)
        if len(self.overlap) != len(self.windowsizes):
            raise ValueError(
                f"overlap has {len(self.overlap)} entries but windowsizes has "
                f"{len(self.windowsizes)}; one overlap value is required per pass."
            )
        for i, (window, overlap) in enumerate(zip(self.windowsizes, self.overlap)):
            sizes = _axes(window, f"windowsizes[{i}]")
            offsets = _axes(overlap, f"overlap[{i}]")
            if min(sizes) <= 0:
                raise ValueError(f"windowsizes[{i}] must be positive.")
            if min(offsets) < 0:
                raise ValueError(f"overlap[{i}] must be nonnegative.")
            if any(o >= w for o, w in zip(offsets, sizes)):
                raise ValueError(
                    f"overlap[{i}]={overlap} must be smaller than "
                    f"windowsizes[{i}]={window}."
                )

        if type(self.num_iterations) is not int or not (
            1 <= self.num_iterations <= len(self.windowsizes)
        ):
            raise ValueError(
                "num_iterations out of range: must be between 1 and len(windowsizes)."
            )

    def to_yaml(self, path):
        """Save validated settings and an optional adjacent NumPy mask."""
        self.validate()
        path = pathlib.Path(path)
        data = {}
        for field in fields(self):
            if not field.init:
                continue
            value = getattr(self, field.name)
            if isinstance(value, pathlib.Path):
                value = str(value)
            elif isinstance(value, np.generic):
                value = value.item()
            data[field.name] = value

        if self.static_mask is not None:
            mask_path = path.with_suffix(".mask.npy")
            with _snapshot_file(mask_path, "wb") as stream:
                np.save(stream, self.static_mask, allow_pickle=False)
            data["static_mask"] = mask_path.name
        _write_yaml(path, data)

    @classmethod
    def from_yaml(cls, path):
        """Load settings, resolving a mask filename beside the YAML file.

        Missing settings use their defaults. Unknown keys are ignored.
        """
        path = pathlib.Path(path)
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_SettingsLoader)
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise ValueError("PIV settings YAML must contain a mapping.")

        kwargs = {
            field.name: _as_tuple(data[field.name])
            for field in fields(cls)
            if field.init and field.name in data
        }
        for key in ("filepath_images", "save_path"):
            if isinstance(kwargs.get(key), str):
                kwargs[key] = pathlib.Path(kwargs[key])
        mask = kwargs.get("static_mask")
        if mask is not None:
            if (
                not isinstance(mask, str)
                or not mask.endswith(".npy")
                or (pathlib.Path(mask).name != mask)
            ):
                raise ValueError("static_mask must name an adjacent .npy file.")
            with _snapshot_file(path.parent / mask, "rb") as stream:
                kwargs["static_mask"] = np.load(stream, allow_pickle=False)
        return cls(**kwargs)
