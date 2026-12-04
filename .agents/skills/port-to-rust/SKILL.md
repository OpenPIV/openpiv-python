---
name: port-to-rust
description: >-
  Guides porting performance-critical OpenPIV numerical hot paths to crates/openpiv_rust while preserving dual-backend parity (backend="auto"|"rust"|"scipy"), f32 hot-path performance, and test safety. Use when adding or modifying Rust-accelerated functions in openpiv_rust and wiring them into Python modules.
---

# Porting Numerical Hot Paths to `openpiv_rust`

This skill guides the agent in porting performance-critical numerical kernels from Python/SciPy to `crates/openpiv_rust/src/lib.rs` while maintaining dual-backend parity and clean, minimal Rust code.

## When to Use

Run this workflow whenever:
1. Porting a numerical bottleneck to `crates/openpiv_rust/src/lib.rs`.
2. Adding a new `backend` parameter to a Python function in `openpiv/`.
3. Optimizing existing Rust kernels (e.g., `f32` hot paths, FFT plan caching, Rayon parallelism).

---

## Design Constraints

1. **Minimal & Readable `lib.rs`**: Keep `crates/openpiv_rust/src/lib.rs` minimal, clear, and readable. Only port core numerical hot paths where major speedup is achievable (e.g., keep `replace_nans` in Python/NumPy).
2. **`f32` Hot Paths**: Prefer `f32` in Rust hot paths for SIMD/memory throughput where numerical precision requirements allow.
3. **Explicit `backend` Control**: Every Rust-accelerated Python function MUST accept `backend: str = "auto"`:
   - `"auto"`: Uses `openpiv_rust` if installed, falls back cleanly to Python/SciPy.
   - `"rust"`: Uses `openpiv_rust`. Raises an informative `ImportError` if not compiled/installed.
   - `"scipy"` / `"python"`: Forces the pure Python/SciPy reference path.
4. **Dual-Backend Parity**: Rust outputs MUST match Python/SciPy reference outputs within floating-point tolerance.
5. **Test Suite Safety**: Rust-specific test modules MUST start with `openpiv_rust = pytest.importorskip("openpiv_rust")` so SciPy-only environments pass cleanly.

---

## Implementation Workflow

1. **Implement the Kernel**: Add the Rust function in `crates/openpiv_rust/src/lib.rs` and register it in the `#[pymodule]` block.
2. **Build the Extension**:
   ```bash
   uv run maturin develop --manifest-path crates/openpiv_rust/Cargo.toml --release
   ```
3. **Wire the Python Wrapper**: Add `backend: str = "auto"` dispatch and clean fallback in the target `openpiv/*.py` module.
4. **Add Parity Tests**: Add tests comparing `"rust"` vs `"scipy"` outputs in `openpiv/test/test_dual_backends.py` (or a dedicated `openpiv/test/test_rust_*.py` with `pytest.importorskip("openpiv_rust")`).

---

## Verification & Quality Gates

Run all of the following before completing the change:

```bash
# Rust unit tests and clippy
cargo test --manifest-path crates/openpiv_rust/Cargo.toml
cargo clippy --manifest-path crates/openpiv_rust/Cargo.toml -- -D warnings

# Python parity & full test suite
uv run pytest openpiv/test/test_dual_backends.py -v
uv run pytest openpiv/test -v

# Linting
uv run ruff check openpiv

# Benchmark to confirm measurable speedup
uv run python benchmarks/run_benchmarks.py
```

If `Cargo.toml` or `Cargo.lock` changed, also run:
```bash
uv run python .agents/skills/security-audit/scripts/audit_deps.py
```
