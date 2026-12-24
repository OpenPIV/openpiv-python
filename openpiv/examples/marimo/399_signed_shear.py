import marimo

__generated_with = "0.26.1"
app = marimo.App()

@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from openpiv import windef
    return mo, np, plt, windef

@app.cell
def _(mo):
    mo.md(r"""
    # Signed shear and Cartesian row alignment

    **Issue #399** — Vary signed shear; rows (y upward) stay aligned with velocities and flags.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    shear = mo.ui.slider(-0.08, 0.08, value=0.04, step=0.01, label="Shear coefficient (per px)")
    mo.md(f"Shear `u = {shear.value} * y` (y upward): each image row is shifted by `-shear * (row - 96)` px in columns.")
    return shear

@app.cell
def _(np, shear, windef):
    _rng = np.random.default_rng(42)
    _a = _rng.integers(0, 256, (192, 192), dtype=np.uint8)
    a_img = _a
    b_img = np.array([np.roll(_a[i], int(round(-float(shear.value) * (i - 96))), axis=0) for i in range(192)])
    x, y, u, v, flags = windef.PIVProcessor(windef.Settings(num_iterations=1, backend="scipy")).process(a_img, b_img)
    return flags, u, x, y

@app.cell
def _(mo, np, flags, u, y):
    _corr = np.corrcoef(y.ravel(), u.ravel())[0, 1]
    mo.md(f"y is increasing upward (min {y.min():.1f}, max {y.max():.1f}); corr(y, u) = **{_corr:.3f}**; flagged vectors: {int(np.sum(flags))}.")
    return

@app.cell
def _(np, shear, u, y):
    _corr = np.corrcoef(y.ravel(), u.ravel())[0, 1]
    assert y.min() < y.max()
    if float(shear.value) != 0:
        assert np.sign(_corr) == np.sign(float(shear.value)), f"corr(y, u)={_corr} does not match shear sign"
        assert abs(_corr) > 0.8
    return

if __name__ == "__main__":
    app.run()
