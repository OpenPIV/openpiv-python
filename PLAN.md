# OpenPIV Speedup & Agent Automation Plan

This plan organizes performance engineering and agent/orchestrator automation into independent workstreams designed to run in parallel across separate branches and `git worktree`s.

---

## Baseline & Immediate Fix (Completed on `master`)

- Fixed `fft_correlate_images()` in `openpiv/pyprocess.py` so `backend="auto"` (now the default) actually dispatches to `openpiv_rust` when installed instead of silently falling back to SciPy.
- Added unit test `test_fft_correlate_images_auto_uses_rust_when_available` in `openpiv/test/test_dual_backends.py`.
- Scheduled recurring weekly dependency security audit (`audit_deps.py`) + test suite check via `/schedule`.

---

## Worktree & Branch Strategy

Run each workstream in an isolated branch and worktree, then merge sequentially in order (`W1` → `W2` → `W3` → `W4` → `W5`) so Rust changes in `W3` and `W4` never conflict:

```bash
git worktree add ../openpiv-wt-agent-ci   -b feat/agent-automation-ci
git worktree add ../openpiv-wt-py-quick    -b perf/python-quick-wins
git worktree add ../openpiv-wt-rust-deform -b perf/rust-windef-deform
git worktree add ../openpiv-wt-rust-fused  -b perf/rust-fused-piv
git worktree add ../openpiv-wt-3d-batch    -b perf/batch-3d-piv
```

**Guiding constraints:**
- `AGENTS.md` is the single source of truth (`CLAUDE.md` and `GEMINI.md` point to it).
- Keep Rust (`crates/openpiv_rust/src/lib.rs`) minimal, clear, and easy to maintain — only port core numerical hot paths where major speedup is achieved.
- Prefer `f32` in the Rust hot paths for maximum SIMD/memory speed.

---

## Workstream 1: Agent & Orchestrator Readiness (`feat/agent-automation-ci`)

**Goal:** Make coding agents, Copilot, and CI/CD self-verifying with zero manual setup.

1. **Unify Agent Instructions (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`)**
   - Replace stale Poetry/216-test instructions in `CLAUDE.md` with a single canonical `AGENTS.md` (and keep `CLAUDE.md` / `GEMINI.md` as thin pointers or synced copies).
   - Document `uv`, `maturin develop --manifest-path crates/openpiv_rust/Cargo.toml --release`, `pytest openpiv/test -v`, `ruff`, and `.agents/skills/security-audit/scripts/audit_deps.py`.
2. **Fix `.github/workflows/copilot-setup-steps.yml`**
   - Add `dtolnay/rust-toolchain@stable`, `pytest`, `maturin`, and `maturin develop --manifest-path crates/openpiv_rust/Cargo.toml --release` so cloud agents can build and test `openpiv_rust` out of the box.
3. **Deterministic Quality Gates (`pyproject.toml`, `.github/workflows/testing.yml`)**
   - Add `ruff` to `[dependency-groups] dev` and run `ruff check`, `cargo clippy --manifest-path crates/openpiv_rust/Cargo.toml -- -D warnings`, and `cargo test` in CI.
   - Fix test-generated working-tree dirtiness (`openpiv/test/OpenPIV_results_16_test1/field_A0000.png` modified during `pytest`) by redirecting test outputs to `tmp_path`.
4. **Repo-Local Agent Skills (`.agents/skills/`)**
   - Add `port-to-rust` skill encoding the `GEMINI.md` dual-backend parity workflow (`backend="auto"|"rust"|"scipy"`, `maturin develop --release`, `test_dual_backends.py`, `benchmarks/run_benchmarks.py`).
   - Add `release-check` skill (version sync across `pyproject.toml` and `crates/openpiv_rust/Cargo.toml`, `audit_deps.py`, SciPy + Rust test matrices).

**Acceptance:** Clean `git status` after `pytest`, `ruff check` + `cargo clippy` + both SciPy and Rust `pytest` jobs green in CI.

---

## Workstream 2: Pure-Python Quick Wins (`perf/python-quick-wins`)

**Goal:** Eliminate redundant allocations, copies, and full-grid scans in pure Python/NumPy.

1. **`openpiv/windef.py`**:
   - Guard `old_frame_a = frame_a.copy()` and `old_frame_b = frame_b.copy()` behind `if settings.show_all_plots:`.
   - Avoid unnecessary `np.meshgrid` full-array allocations where 1D broadcastable coordinates suffice.
2. **`openpiv/pyprocess.py`**:
   - Eliminate double normalization in `extended_search_area_piv` when `search_area_size > window_size` and `normalized_correlation=True`.
3. **`openpiv/lib.py` (`replace_nans`)**:
   - Replace full-array `sliding_window_view(padded, kernel.shape)` per iteration with neighborhood-only gathers around `nan_indices` (huge speedup when NaN density is low).
4. **Prevent `multiprocessing` + Rayon thread oversubscription (`openpiv/tools.py`, `openpiv/windef.py`)**:
   - When `n_cpus > 1` and `openpiv_rust` is active, cap `RAYON_NUM_THREADS=1` (or `max(1, os.cpu_count() // n_cpus)`) in worker processes to prevent thread thrashing.

**Acceptance:** Numerical parity (`np.allclose`) with `master` across all tests and measurable speedup in `benchmarks/run_benchmarks.py` and `test_performance.py`.

---

## Workstream 3: Rust Window Deformation (`perf/rust-windef-deform`)

**Goal:** Accelerate the dominant `windef` multipass bottleneck (image interpolation & warping) in `openpiv_rust` with minimal, readable Rust code.

1. **Image Warping (`map_coordinates` equivalent) in `crates/openpiv_rust/src/lib.rs`**:
   - Implement a simple, Rayon-parallel 2D bilinear (order=1) and cubic (order=3) `f32` image deformation function with `nearest` boundary clamping, matching `scipy.ndimage.map_coordinates(..., mode="nearest")`.
   - Expose `backend="auto"|"rust"|"scipy"` in `windef.deform_windows` / `multipass_img_deform`.
   - Keep `replace_nans` in Python/NumPy (Workstream 2) rather than duplicating it in Rust.

**Acceptance:** `test_dual_backends.py` and `test_rust_windef.py` pass with numerical parity against SciPy, and `benchmark_windef.py` shows significant end-to-end speedup.

---

## Workstream 4: Fused Rust PIV Pipeline & FFT Plan Caching (`perf/rust-fused-piv`)

**Goal:** Remove Python↔Rust FFI round-trips and repeated FFT planning overhead.

1. **Cache FFT Plans in `crates/openpiv_rust/src/lib.rs`**:
   - Replace per-call `CircularEngine2D::new(win_h, win_w)` / `FullEngine2D::new(...)` planning with a thread-safe cache (`OnceLock<Mutex<HashMap<(usize, usize), Arc<...>>>>`).
2. **Fused `extended_search_area_piv_rust`**:
   - Fuse `sliding_window_array` + zero-mean/unit-std normalization + batched FFT correlation + subpixel peak finding + `sig2noise_ratio` inside Rust so intermediate `(N, H, W)` correlation planes never cross the FFI boundary.
3. **`f32` Precision Path**:
   - Add an optional `f32` correlation path (halving memory bandwidth and doubling SIMD width) with parity tests against `f64`.

**Acceptance:** Zero regression on `test_dual_backends.py`, `test_rust_backend.py`, and `test_rust_subpixel.py`; lower peak memory and faster throughput in `benchmarks/run_benchmarks.py`.

---

## Workstream 5: Batched 3D PIV (`perf/batch-3d-piv`)

**Goal:** Replace the triple-nested Python loop in `openpiv/pyprocess3D.py` (`extended_search_area_piv3D`).

1. **Vectorized 3D Window Extraction & Batched `scipy.fft.rfftn` / `irfftn`**:
   - Extract 3D windows via `sliding_window_view` and compute batched 3D cross-correlation over axes `(-3, -2, -1)` instead of per-window `for k ... for m ... for l ...`.
2. **Parity & Performance Tests**:
   - Verify exact numerical match against existing `openpiv/test/test_pyprocess3D.py` and `test_pyprocess3d_fft.py`.
