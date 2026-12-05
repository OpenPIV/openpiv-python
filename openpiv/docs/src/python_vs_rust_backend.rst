.. _python_vs_rust_backend:

Python (NumPy/SciPy) vs. Rust backend
=====================================

OpenPIV is **dual-backend**. Every performance-critical numerical stage can run
in two ways, producing numerically equivalent results:

* **Pure Python reference** — NumPy + SciPy (`scipy.fft`, `scipy.ndimage`,
  `scipy.interpolate`, `scipy.signal`). Always available; no compiler needed.
* **Rust acceleration** — an optional compiled extension, ``openpiv_rust``
  (PyO3 + Rayon + `realfft`/`rustfft`, `f32` hot paths where precision allows).
  Multi-core; several stages are *fused* so large intermediate arrays never
  cross the Python↔Rust boundary.

This page explains **how to install, prepare, select, verify, and reproduce**
results, what is and isn't accelerated, what is/isn't bit-for-bit
backward compatible, and **how to choose parameters**. It complements
:doc:`fft_correlation_backends` (architecture + benchmarks) — note that page's
absolute speedup numbers are hardware/version specific; the numbers here reflect
this codebase and are meant as order-of-magnitude guidance only.

.. contents:: Table of contents
   :depth: 2
   :local:


1. The two backends at a glance
-------------------------------

==============================  =====================================  ==========================================
Aspect                          Pure Python / SciPy                     Rust (``openpiv_rust``)
==============================  =====================================  ==========================================
Compiled toolchain              None                                    Rust (stable) + ``maturin`` to build; or prebuilt wheel
Availability                    Always                                  Only if ``openpiv_rust`` is installed/importable
Selection                       ``backend="scipy"`` / ``"python"``      ``backend="rust"`` / ``"auto"``
Parallelism                     NumPy/SciPy (some threaded FFT) +       Rayon multi-core per batch/window
                                optional ``multiprocessing``
Numerical output                Reference                               Same within floating-point tolerance (not bit-exact)
Precision                       ``f64`` (C float32 inside ndimage       ``f64`` correlation; **`f32`** image
                                for float32 inputs)                     deformation (W3) + spline prefilter
Fused pipeline                  Per-window Python loop                  Single FFI call (W4 `extended_search_area_piv_2d`)
FFT plan reuse                  Per call                                **Cached** per ``(h, w)`` (W4, thread-safe)
==============================  =====================================  ==========================================

Neither backend changes the **algorithm**. Window deformation, spline
interpolation of the displacement field, validation, outlier replacement, and
smoothing are not themselves reimplemented in Rust (see §6).


2. Installing
-------------

Pure Python / SciPy (no Rust)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   # from PyPI
   pip install OpenPIV
   # or editable source checkout
   uv pip install -e .            # Python >= 3.11

That is enough. ``openpiv`` works with **SciPy only**; every ``backend``
defaults to ``"auto"`` which cleanly falls back to SciPy when ``openpiv_rust``
is absent, and ``backend="scipy"`` always works.

Optional Rust backend (``openpiv_rust``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``openpiv_rust`` is an **optional** package imported inside ``try/except``; its
absence is never fatal. To enable acceleration:

* **Prebuilt wheel (preferred, no compiler).** If a wheel for your platform is
  available (``openpiv_rust``; versions are kept in sync with ``openpiv`` —
  e.g. both ``0.26.3`` here), install it into the same environment:

  .. code-block:: bash

     pip install openpiv_rust        # or: uv pip install openpiv_rust

* **Build from source.** Requires a stable **Rust** toolchain
  (`rustup <https://rustup.rs>`_, ``cargo``) and `maturin
  <https://www.maturin.rs/>`_; Python >= 3.11. From a source checkout of
  OpenPIV:

  .. code-block:: bash

     uv pip install maturin
     uv run maturin develop --manifest-path crates/openpiv_rust/Cargo.toml --release

  ``--release`` matters: an unoptimized Rust build is slower than SciPy.
  On macOS, building/tests need link args ``-C link-arg=-undefined
  -C link-arg=dynamic_lookup`` for PyO3 ``extension-module`` (``maturin`` does
  this for you; raw ``cargo test`` does not — clippy is unaffected).

Keep ``openpiv`` and ``openpiv_rust`` versions aligned. The Rust extension is
versioned in ``crates/openpiv_rust/Cargo.toml`` and shipped alongside
``openpiv``; a mismatched pair is not supported.

Verify it loaded
^^^^^^^^^^^^^^^^

.. code-block:: python

   import openpiv
   print(openpiv.__version__)                      # e.g. '0.26.3'

   try:
       import openpiv_rust
       print("openpiv_rust: available")
       print(hasattr(openpiv_rust, "extended_search_area_piv_2d"))  # fused W4 API
   except ImportError:
       print("openpiv_rust: NOT installed (SciPy-only mode)")

   from openpiv import pyprocess, windef
   print("pyprocess.HAS_RUST =", pyprocess.HAS_RUST)
   print("windef.HAS_RUST    =", windef.HAS_RUST)

``openpiv_rust`` exposes **no** ``__version__`` attribute; use
``importlib.metadata.version("openpiv_rust")`` for its installed version.


3. Preparing inputs
-------------------

Both backends accept the same data; the Rust path converts internally.

* **Arrays.** 2D image frames (``frame_a``, ``frame_b``) and correlation
  windows; integer or float inputs are converted. Rust converts to
  **C-contiguous** arrays (`np.ascontiguousarray`) and to ``f32``/``f64`` as
  required — non-contiguous slices are handled, but contiguous input is faster.
* **Frame shape/dtype.** No required dtype; ``float32`` images are used directly,
  others are cast. Keep frames finite where possible (PIV handles masked/NaN
  regions separately, not inside correlation).
* **Masks.** Masked regions are *not* passed into Rust correlation; OpenPIV
  zeros masked pixels and rebuilds ``np.ma.MaskedArray`` masks around the call.
  ``replace_outliers`` fills invalid vectors before inpainting (always NumPy).
* **Window grid.** ``window_size``/``overlap`` are per-pass; ``num_iterations``
  must equal ``len(windowsizes) == len(overlap)`` for multi-pass
  (``PIVSettings`` validates this; ``multipass_img_deform`` raises a clear
  ``ValueError`` if a pass index exceeds the configured passes).
* **Nothing else changes.** Same ``PIVSettings``, same `dt`, same
  `correlation_method`, `subpixel_method`, `sig2noise_method`, etc.


4. Selecting the backend
------------------------

Values
^^^^^^

* ``"auto"`` **(default)** — use ``openpiv_rust`` if installed; **fall back
  cleanly to SciPy** otherwise. Safe everywhere.
* ``"rust"`` — **require** Rust. Raises ``ImportError`` ("openpiv_rust is not
  installed. Build with maturin …") if missing, or if a needed symbol is absent.
  Use this to *assert* acceleration (and to fail fast in CI).
* ``"scipy"`` / ``"python"`` — force the pure NumPy/SciPy reference. Use for
  reproducibility, debugging parity, or environments without a Rust wheel.
  ``"python"`` is accepted where listed; ``"scipy"`` always.

Invalid values raise ``ValueError`` ("Unknown backend …").

Where to set it
^^^^^^^^^^^^^^^

* **Per call**, keyword ``backend=...`` on any accelerated function (§6).
* **Multi-pass:** ``settings.backend`` (a ``PIVSettings`` field, default
  ``"auto"``; see ``openpiv/settings.py``). ``windef.first_pass``,
  ``windef.multipass_img_deform``, ``windef.simple_multipass``,
  ``windef.multigrid_windef``, ``windef.piv`` all honor it. Per-pass override:
  ``multipass_img_deform(..., backend=...)`` (defaults to ``settings.backend``
  when ``None``); window-deformation sub-calls honor the same backend.
* **Top level:** ``piv.simple_piv(..., backend=...)``,
  ``piv.process_pair(..., backend=...)`` forward it through correlation,
  subpixel, sig2noise, and outlier-adjacent Rust stages.

Examples
^^^^^^^^

.. code-block:: python

   from openpiv import piv, pyprocess, windef

   # one-shot; auto -> Rust if available, else SciPy
   x, y, u, v, s2n = piv.simple_piv("a.bmp", "b.bmp", backend="auto")

   # force pure SciPy reference
   u, v, s2n = pyprocess.extended_search_area_piv(
       frame_a, frame_b, window_size=32, overlap=16,
       search_area_size=32, backend="scipy")

   # assert Rust (raises ImportError if openpiv_rust missing)
   u, v, s2n = pyprocess.extended_search_area_piv(
       frame_a, frame_b, window_size=32, overlap=16,
       search_area_size=32, backend="rust")

   # multi-pass
   settings = windef.PIVSettings()          # windef.Settings alias
   settings.windowsizes = (64, 32, 16)
   settings.overlap = (32, 16, 8)
   settings.num_iterations = 3
   settings.backend = "rust"                # 'auto' | 'rust' | 'scipy'
   x, y, u, v, flags = windef.simple_multipass(frame_a, frame_b, settings)


5. Knowing what actually ran
----------------------------

There is **no global log** of which backend executed a given call, and no
record attached to results. Determine it explicitly:

* **Capability:** ``pyprocess.HAS_RUST`` / ``windef.HAS_RUST`` (set at import by
  trying ``import openpiv_rust``); ``hasattr(openpiv_rust, "<symbol>")`` for a
  specific kernel (e.g. ``extended_search_area_piv_2d``, ``deform_image_2d``).
* **Force & observe:** run once with ``backend="rust"`` — success means Rust
  actually ran; ``ImportError`` means it couldn't. Run once with
  ``backend="scipy"`` for the reference. Compare outputs (§7).
* **Assert in code:** ``assert pyprocess.HAS_RUST`` before ``backend="rust"``.
* **Version:** ``openpiv.__version__`` and
  ``importlib.metadata.version("openpiv_rust")``; `python -V`. Save these with
  results for reproducibility.
* **Fused vs per-window (W4):** on the Rust path, ``extended_search_area_piv``
  uses the fused `extended_search_area_piv_2d` **iff** ``backend in
  ('rust','auto'(+Rust))`` **and** ``correlation_method in ('circular','linear')``
  **and** ``not use_vectorized``; otherwise it uses the per-window Rust path,
  and ``backend='scipy'`` uses SciPy. ``use_vectorized=True`` disables fusion
  (and is independent of backend).


6. What is accelerated vs. always Python
----------------------------------------

**Rust-accelerated** (each accepts ``backend='auto'|'rust'|'scipy'|'python'``;
"auto"→Rust when available; exact `openpiv_rust` symbol in parentheses):

* ``pyprocess.extended_search_area_piv`` — full single-pass PIV; on W4 uses
  **fused** `extended_search_area_piv_2d` (sliding windows + normalization +
  masking + batched FFT correlation + subpixel + sig2noise in one FFI call;
  correlation planes never cross FFI) for circular/linear, non-vectorized Rust.
* ``pyprocess.fft_correlate_images`` (`fft_correlate_circular` /
  `fft_correlate_linear`, `fast_batch_cross_correlation`).
* ``pyprocess.sliding_window_array`` (`sliding_window_array`).
* ``pyprocess.find_subpixel_peak_position`` (Rust `find_subpixel_peak_position`;
  raw batched `openpiv_rust.batch_find_subpixel_peak_position`).
* ``pyprocess.sig2noise_ratio`` (`sig2noise_ratio`; peak2peak/peak2mean).
* ``pyprocess.correlation_to_displacement`` (Rust `batch_correlation_to_displacement`
  inside Rust; ``openpiv_rust.batch_correlation_to_displacement`` is the raw
  extension symbol; ``vectorized_correlation_to_displacements`` is the NumPy path).
* ``validation.local_norm_median_val`` (`local_norm_median_val`; Westerweel
  normalized median).
* ``windef.deform_windows`` / ``windef._deform_image`` (`deform_image_2d`;
  **f32** bilinear `order=1` / cubic `order=3`, `mode="nearest"`, Rayon; order
  1/3 only — other orders fall back to SciPy `map_coordinates`).
* **Multi-pass:** the per-pass correlation inside ``windef.multipass_img_deform``
  and the image-warping both honor ``backend``; symmetric deformation warps
  **both** frames in Rust.
* ``openpiv_rust.normalize_intensity`` / `normalize_intensity_core`,
  `openpiv_rust.extended_search_area_piv_2d` (optional `precision='f32'`),
  `openpiv_rust.rect_bivariate_spline` (kx=ky=3 s=0; in-knot; used by
  `windef.create_deformation_field`/`multipass`/`deform_windows` with scipy
  fallback), plus low-level `f32` B-spline (`spline_filter1d_pad16_f32`) used by
  `deform_image_2d`.

**Always pure NumPy/SciPy (no ``backend``; identical in both modes):**

* Displacement-field spline (`windef.create_deformation_field`, `u_pre`/`v_pre`):
  `scipy.interpolate.RectBivariateSpline`. **Rust `rect_bivariate_spline`**
  (`kx=ky=3, s=0`, parity ~1e-15) is used when `backend='auto'|'rust'`,
  order 3, **and** the evaluation grid is inside the knot range; otherwise SciPy
  is used (SciPy extrapolates outside knots, Rust does not). SciPy still always
  runs for `order != 3`.
* `scipy.ndimage.map_coordinates` for **masks** (`grid_mask`) and for
  non-1/3 interpolation orders; `scipy.ndimage` image ops. (Displacement spline
  `RectBivariateSpline` has a Rust path, §6.)
* **Outlier replacement / NaN inpainting** — `filters.replace_outliers`,
  `lib.replace_nans` (kept in NumPy per project rules).
* **Validation logic** — `validation.typical_validation`, `global_val`,
  `global_std`, `sig2noise_val`, `local_median_val`, `smoothn`
  (`smoothn.smoothn`, penalized-spline smoothing); only
  `local_norm_median_val` has a Rust path.
* Scaling, coordinate transforms, I/O, plotting; `multiprocessing`
  (`tools.Multiprocesser`, `windef.piv(n_cpus=...)`).


7. Numerical parity & backward compatibility
--------------------------------------------

**What is guaranteed.** Rust and SciPy outputs match **within floating-point
tolerance**, not bit-for-bit. The repo's parity tests use ``atol/rtol`` (e.g.
``1e-4``; multi-pass ``<1e-4``; grids compared with ``array_equal``; flags
compared with ``array_equal``). `f32` image deformation adds ~`1e-4`-level
noise. If you need a fixed reference, use ``backend="scipy"``.

**What is NOT guaranteed.**

* **Not bit-identical.** FFT kernels, reduction order, `f32` vs `f64`, and Rust
  normalization differ in the last bits; downstream integer/flag edges can flip
  on tie/threshold boundaries. Compare with `np.allclose`, not `==`.
* **`f32` image deformation** (`deform_image_2d`) is lower precision than
  SciPy-on-`f32` and differs from older SciPy-only warping at ~`1e-4`.
  Correlation itself is `f64` by default; **W4-3 optional `precision='f32'`**
  computes circular correlation in `f32` (halved memory bandwidth, wider SIMD)
  then converts back to `f64` for subpixel + sig2noise, parity ~`1e-3`; not
  bit-exact. `f32` applies only to the fused Rust circular path.
* **Backend default changed to `"auto"`.** On environments *with*
  ``openpiv_rust``, results come from Rust by default; older SciPy-only runs
  were `backend`-less SciPy. To reproduce an old result, force
  ``backend="scipy"``. If a downstream pipeline can't pass `backend`, pin
  ``HAS_RUST`` off / don't install ``openpiv_rust``.
* **`backend` keyword is new.** Older OpenPIV versions have no `backend`
  parameter (and no `PIVSettings.backend`); code written for them is SciPy-only.
* **Reliability changes on this branch** (no numeric change, but observable):
  `multipass_img_deform` **no longer mutates** `settings.sig2noise_method`
  (previously set to `None` when `sig2noise_validate=False`); invalid
  `num_iterations` now raises a clear ``ValueError`` instead of `IndexError`;
  the all-vectors-invalid case raises a clearer ``ValueError``; a stray debug
  `print` was removed. `sig2noise_method` is still set to `None` *internally*
  for a pass when `sig2noise_validate=False` (saving sig2noise computation),
  without touching your settings object.
* **Version matching.** Different `openpiv`/`openpiv_rust` versions, different
  SciPy versions, `RAYON_NUM_THREADS`, and CPU features can shift last-bit
  results. Record versions + `backend` + parameters with results.

**Knowing what was running when results differ.** If a result changed vs. an
older run, first check: (a) was `openpiv_rust` installed then vs now? (b)
`backend` value; (c) fused W4 vs per-window vs SciPy; (d) `use_vectorized`;
(e) `correlation_method`, `subpixel_method`, `sig2noise_method`,
`normalized_correlation`, `width`, `interpolation_order`,
`interpolation_order2`, `deformation_method`, `num_iterations`,
`windowsizes`, `overlap`; (f) versions. Re-run both backends and compare with
`np.allclose(..., atol=1e-4)`. `backend="scipy"` is the ground truth.


8. Choosing parameters (backend + accuracy/speed)
-------------------------------------------------

**Backend choice**

* **`"auto"`** — default; Rust if present. Best for production speed with SciPy
  fallback. 
* **`"rust"`** — require acceleration; use in performance tests / CI that must
  prove Rust ran; fails loudly if missing.
* **`"scipy"`/`"python"`** — reference/debug/reproducibility; comparing
  backends; environments without a Rust wheel; when you suspect a Rust-parity
  issue.
* Choose **per call** for mixed pipelines (e.g. Rust correlation + SciPy
  post-processing is already the design; you only control the accelerated
  stages).

**Accuracy / speed knobs (independent of backend; passed identically to both)**

* ``correlation_method``: ``"circular"`` (faster; periodic; default in
  multi-pass) vs ``"linear"`` (zero-padded full correlation; often
  ``normalized_correlation=True``; larger search areas). Both accelerated;
  fused W4 supports both.
* ``subpixel_method``: ``"gaussian"`` (default), ``"centroid"``,
  ``"parabolic"``. Rust `f64`.
* ``sig2noise_method``: ``"peak2mean"`` (default; `PIVSettings`) or
  ``"peak2peak"`` or ``None``; ``width`` (peak exclusion, default 2).
  **Multi-pass:** ``settings.sig2noise_validate=False`` → sig2noise **not
  computed** on multipass steps (local `sig2noise_method=None`; saves time);
  ``settings.sig2noise_validate=True`` → computed + used in validation. If you
  don't need sig2noise, set ``None``/disable to skip work.
* ``normalized_correlation``: normalize intensity per window + normalized
  correlation; slower, often more robust; accelerated; interacts with
  ``search_area_size > window_size`` (auto extended-search masking; circular
  scaling handled in Rust to match SciPy).
* ``search_area_size`` vs ``window_size``: larger search area → more dynamic
  range, more compute; single-pass `extended_search_area_piv`.
* **Multi-pass window deformation (`windef`):** ``num_iterations``,
  ``windowsizes`` (coarse→fine; one per pass; length == num_iterations),
  ``overlap``, ``window_size`` per pass; ``deformation_method``:
  ``"symmetric"`` (warp both frames ±u/2,±v/2; **Rust warps both**; default) vs
  ``"second image"`` (warp frame B only); ``interpolation_order``
  (warping; 1 or 3 → Rust, else SciPy; default 3),
  ``interpolation_order2`` (spline of displacement field; always SciPy
  `RectBivariateSpline`, order 3); ``backend``.
* **Validation/outliers (not backend-selectable, same both modes):**
  ``validation_method`` / `typical_validation` settings — ``min_max_u_disp``,
  ``min_max_v_disp``, ``std_threshold``, ``median_threshold``, ``median_size``,
  ``median_normalized``, ``sig2noise_threshold``, ``sig2noise_validate``;
  ``filter_method`` (`localmean`/…), ``max_filter_iteration``,
  ``filter_kernel_size``, ``replace_vectors``; ``smoothn``/``smoothn_p``.
* **Speed/threading:** ``backend="rust"``; ``use_vectorized``; contiguous
  arrays; keep `dt`/masks out of hot loops. Rust uses Rayon —
  ``RAYON_NUM_THREADS``. **Multiprocessing `n_cpus>1`** runs separate
  processes, each with its own Rayon pool → risk of thread oversubscription;
  cap `RAYON_NUM_THREADS=1` (or `max(1, cpu_count // n_cpus)`) per worker.
  Power-of-2 windows (e.g. 32/64) hit optimal FFT sizes. 

**Rule of thumb.** Use `"auto"`. Reach for `"rust"` to guarantee/verify Rust;
`"scipy"` to reproduce a reference or isolate a discrepancy. Treat results as
equal only within tolerance; when a result isn't backward compatible, pin the
backend, versions, and parameters (§7) and re-run both backends.


9. Reproducibility checklist
----------------------------

* Record `openpiv.__version__`, `openpiv_rust` version, Python, SciPy, OS/arch.
* Record `backend`, `correlation_method`, `subpixel_method`,
  `sig2noise_method`, `normalized_correlation`, `use_vectorized`, `width`,
  `dt`, full `PIVSettings`, `num_iterations`, `windowsizes`, `overlap`,
  `deformation_method`, `interpolation_order(2)`, mask settings,
  `RAYON_NUM_THREADS`, `n_cpus`.
* Re-run with `backend="scipy"` and `backend="rust"`; assert
  `np.allclose(atol=1e-4)`. Pin a seed for synthetic inputs.


See also
--------

* :doc:`fft_correlation_backends` — dual-backend architecture + benchmarks.
* :doc:`installation_instruction`, :doc:`windef`, :doc:`api_reference`.
* `AGENTS.md` — dual-backend parity rules for contributors.
* `PLAN.md` — workstreams W1–W5 (W3 Rust window deformation; W4 fused Rust
  pipeline + FFT-plan caching + optional `f32` correlation `precision='f32'`).
