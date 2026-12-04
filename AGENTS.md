# AGENTS.md

Single source of truth for AI coding agents and developers working in **OpenPIV Python** (`OpenPIV` on PyPI, import name `openpiv`).

OpenPIV is a Python library with optional Rust acceleration (`crates/openpiv_rust`) for Particle Image Velocimetry (PIV) analysis of fluid flow images.

---

## Repository Layout

- `openpiv/` — Python package source:
  - `piv.py` — high-level entry points: `simple_piv()`, `piv_example()`, `process_pair()`.
  - `pyprocess.py` — core 2D cross-correlation algorithms: `extended_search_area_piv()`, `get_coordinates()`.
  - `pyprocess3D.py` — 3D PIV algorithms: `extended_search_area_piv3D()`.
  - `windef.py` — window-deformation iterative (multi-pass) PIV: `multipass_img_deform()`, `piv()`; driven by `PIVSettings`.
  - `settings.py` — `PIVSettings` dataclass; defaults point at bundled test data (`openpiv/data/test1/`).
  - `validation.py` — spurious vector detection: `global_val()`, `global_std()`, `sig2noise_val()`, `local_median_val()`.
  - `filters.py` — outlier replacement: `replace_outliers()`, calling `lib.replace_nans()`.
  - `lib.py` — low-level NaN inpainting (`replace_nans()`).
  - `tools.py` — I/O and visualization: `imread()`, `save()`, `display_vector_field()`, `transform_coordinates()`, `Multiprocesser`.
  - `scaling.py` — coordinate scaling and transformation.
  - `preprocess.py` — image preprocessing (background subtraction, masking).
  - `smoothn.py` — robust scalar field smoothing using penalized splines.
  - `phase_separation.py` — solid-phase / liquid-tracer separation utilities.
  - `test/` — `pytest` suite (`conftest.py` forces `Agg` matplotlib backend and patches `plt.show`).
- `crates/openpiv_rust/` — Rust PyO3 extension (`Cargo.toml`, `Cargo.lock`, `src/lib.rs`).
- `benchmarks/` — performance benchmarks (`benchmarks/run_benchmarks.py`, `benchmarks/fft_backends/`).
- `.agents/skills/` — agent workflow skills (`security-audit`, `port-to-rust`, `release-check`).
- `.github/workflows/` — CI (`testing.yml`, `copilot-setup-steps.yml`).
- `pyproject.toml` — packaging via `hatchling` (Python >=3.11) and `[tool.ruff]` lint configuration.

---

## Environment, Build, Test, Lint & Security Commands

Use `uv` for Python environment management and `maturin` for building the Rust extension:

```bash
# Bootstrap environment (Python >= 3.11)
uv venv
uv pip install -e . --group dev

# Build & install openpiv_rust (optional Rust acceleration)
uv run maturin develop --manifest-path crates/openpiv_rust/Cargo.toml --release

# Run Python test suite
uv run pytest openpiv/test -v

# Run Python linter
uv run ruff check openpiv

# Run Rust linter & unit tests
cargo clippy --manifest-path crates/openpiv_rust/Cargo.toml -- -D warnings
cargo test --manifest-path crates/openpiv_rust/Cargo.toml

# Run dependency security audit (MANDATORY before committing dependency/lockfile changes)
uv run python .agents/skills/security-audit/scripts/audit_deps.py
```

### Example Workflow
```bash
uv run python openpiv/tutorials/tutorial1.py
```
Sample test data lives at `openpiv/data/test1/` (`exp1_001_a.bmp`, `exp1_001_b.bmp`), accessed via `importlib.resources.files('openpiv.data').joinpath('test1/...')`.

---

## Rust Acceleration & Dual-Backend Parity Rules

- **Minimal, Readable `lib.rs`**: Keep `crates/openpiv_rust/src/lib.rs` minimal, clear, and readable. Only port core numerical hot paths where major speedup is achievable. Prefer `f32` in Rust hot paths for SIMD/memory throughput where precision requirements allow. Keep `replace_nans` in Python/NumPy.
- **Dual-Backend Parity**: Any performance-critical function offloaded to `openpiv_rust` MUST provide identical numerical results (within floating-point tolerance) to its pure Python/SciPy counterpart.
- **Explicit Backend Control**: Functions accelerated with Rust (`fft_correlate_images`, `find_subpixel_peak_position`, `correlation_to_displacement`, `sig2noise_ratio`, `local_norm_median_val`, `sliding_window_array`, and any new Rust-accelerated functions) must accept a `backend: str = "auto"` parameter:
  - `"auto"`: Uses `openpiv_rust` if installed, falls back cleanly to Python/SciPy.
  - `"rust"`: Uses `openpiv_rust`. Raises an informative `ImportError` if not compiled/installed.
  - `"scipy"` / `"python"`: Forces the pure Python/SciPy reference path.
- **Test Suite Safety**: Rust-specific tests must use `openpiv_rust = pytest.importorskip("openpiv_rust")` at the module top level so test suites pass cleanly in environments without the Rust compiler.
- **Clean Test Outputs**: Tests that write files (plots, `.txt` vector fields, `OpenPIV_results_*` directories) MUST use `pytest`'s `tmp_path` fixture so `git status` remains clean after running tests.

---

## Security & Dependency Auditing

- **Vulnerability Checks**: Before committing any changes that add or update dependencies or lockfiles (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`, `uv.lock`, `requirements.txt`), ALWAYS run:
  ```bash
  uv run python .agents/skills/security-audit/scripts/audit_deps.py
  ```
  Ensure all dependencies have `0` known vulnerabilities across OSV, RustSec, GHSA, and PyPI databases.
- **Security Advisories**: If a vulnerability is flagged (e.g. via Trivy, Dependabot, or Sourcery), immediately upgrade the affected crate/package in `Cargo.toml`/`pyproject.toml`, run `cargo update` or `uv lock`, and adapt any breaking API changes.

---

## File Formatting & Integrity

- **No UTF-8 BOM**: All source and config files (`.py`, `.rs`, `.toml`, `.yml`, `.rst`, `.md`) MUST be saved in standard UTF-8 without byte-order marks (`\xef\xbb\xbf`).

---

## Typical Call Chains

- Quick path: `piv.simple_piv(frame_a, frame_b, plot=False)` -> `(x, y, u, v, s2n)`.
- Full pipeline: `piv.process_pair(frame_a, frame_b)` -> `(x, y, u, v, mask)`.
- Manual pipeline: `pyprocess.extended_search_area_piv()` -> `validation.sig2noise_val()` / `global_val()` -> `filters.replace_outliers()` -> `tools.transform_coordinates()` -> `tools.save()`.
- Multi-pass window deformation: build a `PIVSettings`, then `windef.piv(settings)`.
