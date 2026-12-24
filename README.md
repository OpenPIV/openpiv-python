# OpenPIV
[![Python package](https://github.com/OpenPIV/openpiv-python/actions/workflows/testing.yml/badge.svg)](https://github.com/OpenPIV/openpiv-python/actions/workflows/testing.yml)
[![Wheels](https://github.com/OpenPIV/openpiv-python/actions/workflows/wheels.yml/badge.svg)](https://github.com/OpenPIV/openpiv-python/actions/workflows/wheels.yml)
[![PyPI](https://img.shields.io/pypi/v/openpiv.svg)](https://pypi.org/project/openpiv/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.593157.svg)](https://doi.org/10.5281/zenodo.593157)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)


OpenPIV consists in a Python and Cython modules for scripting and executing the analysis of 
a set of PIV image pairs. In addition, a Qt and Tk graphical user interfaces are in 
development, to ease the use for those users who don't have python skills.

## Warning

The OpenPIV python version is still in its *beta* state. This means that
it still might have some bugs and the API may change. However, testing and contributing
is very welcome, especially if you can contribute with new algorithms and features.


## Test it without installation
Click the link - thanks to BinderHub, Jupyter and Conda you can now get it in your browser with zero installation:
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/openpiv/openpiv-python/master?filepath=openpiv%2Fexamples%2Fnotebooks%2Ftutorial1.ipynb)




## Installing

### Recommended: Using uv (fastest)

[uv](https://github.com/astral-sh/uv) is a fast Python package installer and resolver written in Rust:

    pip install uv
    uv pip install openpiv

To include the optional Rust accelerator: `uv pip install "openpiv[rust]"`.

### Using pip (standard)

Use PyPI: <https://pypi.python.org/pypi/OpenPIV>:

    pip install openpiv

### Or with [uv](https://docs.astral.sh/uv/)

    uv add openpiv

### Note on Conda/Anaconda

⚠️ **Conda packages are no longer actively maintained.** The conda-forge package may be outdated.

If you previously installed OpenPIV via conda, you can migrate to pip or uv:

    # Remove the conda package
    conda remove openpiv
    
    # Install with pip or uv
    pip install openpiv
    # or
    uv pip install openpiv
    
    
### To build from source

Clone using git:

    git clone https://github.com/OpenPIV/openpiv-python.git
    cd openpiv-python

To build the Rust acceleration extension locally (requires Rust toolchain and maturin):

    pip install maturin
    maturin develop --release -m crates/openpiv_rust/Cargo.toml
    pip install -e .


## High-Performance Dual-Backend Acceleration (Rust & SciPy)

OpenPIV features a parallel dual-backend architecture designed for high throughput without sacrificing numerical reproducibility:

* **⚡ Parallel Rust Backend (`openpiv_rust`)**: Multithreaded execution across all CPU cores using Rayon and real-to-complex FFTW/RustFFT routines. Delivers up to **580x** faster outlier validation, **19x** faster subpixel peak interpolation and SNR calculation, **4-6x** faster windowing and FFT cross-correlation, and **3.7x** faster end-to-end PIV pipelines.
* **🐍 Pure Python / SciPy Backend**: Complete, zero-dependency reference implementation that runs everywhere without a compiler.

Plain `pip install openpiv` / `uv pip install openpiv` installs the pure Python/SciPy backend. To also get the pre-compiled Rust acceleration wheels, install the optional `rust` extra:

    pip install "openpiv[rust]"
    # or
    uv pip install "openpiv[rust]"

`backend="auto"` then uses Rust when the extra is installed and falls back to SciPy otherwise.

### Explicit Backend Control

All core processing functions accept a `backend` parameter:

| `backend` Option | Behavior |
| :--- | :--- |
| `"auto"` *(default)* | Automatically selects the parallel Rust backend if available; cleanly and transparently falls back to pure Python/SciPy if not. |
| `"rust"` | Enforces the parallel Rust backend. Raises an informative `ImportError` if the Rust extension is not compiled. |
| `"scipy"` (or `"python"`) | Enforces the pure Python/SciPy reference path. |

Both backends produce identical numerical results (`diff = 0.0`).

---

### Code Examples

#### 1. Quick Analysis with `simple_piv`

```python
from openpiv import piv

# Default: auto-selects fast Rust backend with fallback
x, y, u, v, s2n = piv.simple_piv("exp1_001_a.bmp", "exp1_001_b.bmp", backend="auto")

# Explicitly force the parallel Rust backend
x, y, u, v, s2n = piv.simple_piv("exp1_001_a.bmp", "exp1_001_b.bmp", backend="rust")

# Explicitly force the SciPy reference backend
x, y, u, v, s2n = piv.simple_piv("exp1_001_a.bmp", "exp1_001_b.bmp", backend="scipy")
```

#### 2. Standard PIV with `extended_search_area_piv`

```python
from openpiv import pyprocess, tools

frame_a = tools.imread("exp1_001_a.bmp")
frame_b = tools.imread("exp1_001_b.bmp")

# Run with parallel Rust acceleration
u, v, s2n = pyprocess.extended_search_area_piv(
    frame_a,
    frame_b,
    window_size=32,
    overlap=16,
    search_area_size=32,
    correlation_method="circular",
    backend="rust",  # 'auto', 'rust', or 'scipy'
)
```

#### 3. One or more passes with the same processor

Use `windef.PIVProcessor` to process prepared image arrays. The first pass
correlates the original images. Each additional pass uses the previous
displacements to deform the images and refine the estimate.

```python
from openpiv import tools, windef

settings = windef.PIVSettings(
    windowsizes=(64, 32, 16),
    overlap=(32, 16, 8),
    num_iterations=1,
    backend="scipy",
)
processor = windef.PIVProcessor(settings)
frame_a = tools.imread(settings.filepath_images / settings.frame_pattern_a)
frame_b = tools.imread(settings.filepath_images / settings.frame_pattern_b)

# Inspect the coarse field, then run all three passes from the original images.
coarse = processor.process(frame_a, frame_b)
settings.num_iterations = 3
x, y, u, v, flags = processor.process(frame_a, frame_b)
```

The processor reads the current settings on each call. Use `scipy` or `python`
to study the NumPy/SciPy implementation, `rust` for installed acceleration,
or `auto` for automatic selection. Coordinates and displacements are in pixels
with positive y upward. True flags identify invalid vectors. Batch processing
with `windef.piv(settings)` also applies the time interval and spatial scaling.

`processor.process()` runs without reading files, creating figures or writing
results, even when the settings came from a batch with plotting enabled.
For batch runs, `save_plot` writes the final PNG, `show_plot` displays the
final field, and `show_all_plots` enables intermediate diagnostics. To draw
an existing field without displaying it, use `show=False` with
`tools.display_vector_field()` or `tools.display_vector_field_from_arrays()`
and save or close the returned figure yourself.

To include the dynamic mask from a prepared image pair, pass all three
outputs to the processor.

```python
a, b, image_mask = windef.prepare_images(
    settings.filepath_images / settings.frame_pattern_a,
    settings.filepath_images / settings.frame_pattern_b,
    settings,
)
x, y, u, v, flags = processor.process(a, b, image_mask=image_mask)
```

A true mask pixel excludes the corresponding window center before validation
and filtering on every pass. The pair mask combines with the static mask
without changing the settings. With a mask, `u` and `v` are NumPy masked
arrays. Use `np.ma.getmaskarray(u)` for exclusions and `flags` for outliers.
For an ROI, supply the pair mask in cropped image coordinates. The static
mask may cover the original image or the cropped ROI.

Parallel Rust batches use fresh worker processes so a previous serial run
can safely initialize the Rust thread pool. In scripts, put calls to
`windef.piv(settings)` with `n_cpus > 1` inside an `if __name__ == "__main__":`
guard. Use one worker for interactive sessions without an importable script.

The `piv.simple_piv` and `piv.process_pair` shortcuts remain available for
single-pass analysis with an optional extended search area. They return
signal-to-noise values and invalid-vector flags, respectively, as their
fifth output. Both shortcuts now divide displacement by `dt` exactly once.
If you previously divided their results by `dt` manually, remove that step.
Both accept floating-point images without discarding fractional intensities.

The `windef.simple_multipass` and `windef.multigrid_windef`
functions use the shared processor.

---

## Documentation

The OpenPIV documentation is available on the project web page at <http://openpiv.readthedocs.org>

## Demo notebooks 

1. [Tutorial Notebook 1](https://nbviewer.jupyter.org/github/OpenPIV/openpiv-python-examples/blob/main/notebooks/tutorial1.ipynb)
2. [Tutorial notebook 2](https://nbviewer.jupyter.org/github/OpenPIV/openpiv-python-examples/blob/main/notebooks/tutorial2.ipynb)
3. [Dynamic masking tutorial](https://nbviewer.jupyter.org/github/OpenPIV/openpiv-python-examples/blob/main/notebooks/masking_tutorial.ipynb)
4. [Multipass with Windows Deformation](https://nbviewer.jupyter.org/github/OpenPIV/openpiv-python-examples/blob/main/notebooks/window_deformation_comparison.ipynb)
5. [Multiple sets in one notebook](https://nbviewer.jupyter.org/github/OpenPIV/openpiv-python-examples/blob/main/notebooks/all_test_cases_sample.ipynb)
6. [3D PIV](https://nbviewer.org/github/OpenPIV/openpiv-python-examples/blob/main/notebooks/PIV_3D_example.ipynb)


These and many additional examples are in another repository: [OpenPIV-Python-Examples](https://github.com/OpenPIV/openpiv-python-examples)


## Contributors

1. [Alex Liberzon](http://github.com/alexlib)
2. [Roi Gurka](http://github.com/roigurka)
3. [Zachary J. Taylor](http://github.com/zjtaylor)
4. [David Lasagna](http://github.com/gasagna)
5. [Mathias Aubert](http://github.com/MathiasAubert)
6. [Pete Bachant](http://github.com/petebachant)
7. [Cameron Dallas](http://github.com/CameronDallas5000)
8. [Cecyl Curry](http://github.com/leycec)
9. [Theo Käufer](http://github.com/TKaeufer)
10. [Andreas Bauer](https://github.com/AndreasBauerGit)
11. [David Bohringer](https://github.com/davidbhr)
12. [Erich Zimmer](https://github.com/ErichZimmer)
13. [Peter Vennemann](https://github.com/eguvep)
14. [Lento Manickathan](https://github.com/lento234)
15. [Yuri Ishizawa](https://github.com/yuriishizawa)


Smoothing: `smoothn.py` provides scalar field smoothing for velocity fields (1D, 2D, and N-D) with support for missing data (NaNs) and masked arrays using `scipy.interpolate` and robust penalized spline methods. It is covered under the OpenPIV GPL v3 license. Based on discretized smoothing principles from D. Garcia (2010).

## Getting started with PIVSettings (YAML)

You can configure a PIV run with `PIVSettings` and optionally store it in YAML:

```python
from openpiv import windef

# 1. Create settings in Python
settings = windef.Settings()
settings.filepath_images = "./images"
settings.save_path = "./results"
settings.frame_pattern_a = "frame_a_*.tif"
settings.frame_pattern_b = "frame_b_*.tif"
settings.windowsizes = (64, 32, 16)
settings.overlap = (32, 16, 8)

# Save to YAML for reuse / sharing
settings.to_yaml("my_settings.yaml")

# Load from YAML later
settings = windef.Settings.from_yaml("my_settings.yaml")

# Run PIV
run_dir = windef.piv(settings)
print(run_dir)
```

You can also pass Python settings directly to `windef.piv()`. Each batch
validates the settings again, including edits made after construction.
Set `num_iterations` to the number of passes to run. It defaults to 3 and
cannot exceed the number of window sizes. Provide one overlap per window.
For rectangular windows, both axes must have a nonnegative overlap smaller
than the corresponding window dimension.

The first batch creates `OpenPIV_results_16_test1` in this example. If that
directory exists, the next batch creates a sibling ending in `_2`, then
`_3`, and so on. Use the returned path to find the current vector files.

- `settings.yaml` records all settings, including defaults and absolute input
  and output directories. Update those paths if you move the images.
- `settings.mask.npy` stores the optional static mask. Keep it beside the YAML
  file when copying the configuration.
- `run_metadata.yaml` records the UTC start time, OpenPIV and Python versions,
  batch status and the FFT backend and precision. SciPy precision depends on
  the input dtype. Other processing steps can use different backends.

To repeat a run with the same input files, load its snapshot. If the backend
is `auto`, the choice can change with the installed Rust extension.

```python
saved = windef.Settings.from_yaml(run_dir / "settings.yaml")
repeat_dir = windef.piv(saved)
```

New files use ordinary YAML sequences. Older OpenPIV tuple tags are also
accepted. Unknown settings are ignored, and empty documents use defaults.

## How to cite this work
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.593157.svg)](https://doi.org/10.5281/zenodo.593157)

If you use OpenPIV in your scientific research, please cite the persistent software archive on Zenodo:

```bibtex
@software{openpiv_python,
  author       = {Liberzon, Alex and K{\"a}ufer, Theo and Bauer, Andreas and Vennemann, Peter and Zimmer, Erich and contributors},
  title        = {OpenPIV: Python and Rust Acceleration for Particle Image Velocimetry},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v0.26.4},
  doi          = {10.5281/zenodo.593157},
  url          = {https://doi.org/10.5281/zenodo.593157}
}
```




