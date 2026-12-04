---
name: release-check
description: >-
  Pre-release verification checklist for OpenPIV and openpiv_rust. Checks version synchronization across pyproject.toml and crates/openpiv_rust/Cargo.toml, dependency security audits, linting, and both SciPy-only and Rust-enabled test suites. Use before tagging a release, cutting a release PR, or performing final merge verification.
---

# OpenPIV Pre-Release Verification Checklist

This skill guides the agent through all required quality, security, version-sync, and dual-backend checks before tagging a release or signing off on a milestone merge.

## When to Run

Run this checklist whenever:
1. Preparing to tag a new release or publish wheels/sdist.
2. Cutting a release PR.
3. Performing final post-merge verification across workstreams.

---

## Pre-Release Checklist

### 1. Version Synchronization
- Check `version` in `pyproject.toml` and `crates/openpiv_rust/Cargo.toml` (and `project.optional-dependencies.rust` in `pyproject.toml`) to ensure they are aligned or intentionally versioned per release notes.

### 2. File Formatting & Working Tree Cleanliness
- Verify all `.py`, `.rs`, `.toml`, `.yml`, `.rst`, and `.md` files are saved in UTF-8 without BOM (`\xef\xbb\xbf`).
- Verify `git status` is clean both before and after running the test suite.

### 3. Dependency Security Audit
```bash
uv run python .agents/skills/security-audit/scripts/audit_deps.py
```
Must exit `0` with `0` known vulnerabilities across Rust (`Cargo.lock`) and Python (`uv.lock` / environment).

### 4. Linting & Rust Checks
```bash
uv run ruff check openpiv
cargo clippy --manifest-path crates/openpiv_rust/Cargo.toml -- -D warnings
cargo test --manifest-path crates/openpiv_rust/Cargo.toml
```

### 5. Dual Test Matrix (Rust + SciPy-Only)
- **Rust-enabled**:
  ```bash
  uv run maturin develop --manifest-path crates/openpiv_rust/Cargo.toml --release
  uv run pytest openpiv/test -v
  ```
- **SciPy-only** (verifies `pytest.importorskip("openpiv_rust")` and pure-Python fallbacks):
  Run `pytest openpiv/test -v` in an environment without `openpiv_rust` installed (or verify the `test-scipy` matrix in `.github/workflows/testing.yml`).

### 6. Benchmarks
```bash
uv run python benchmarks/run_benchmarks.py
uv run python benchmarks/fft_backends/benchmark_windef.py
```
Confirm no performance regressions and measurable speedup for Rust-accelerated paths.
