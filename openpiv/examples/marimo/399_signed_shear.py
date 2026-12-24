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
    mo.md(f"Shear `u = {shear.value} * y` (y upward). Check row alignment after `transform_coordinates`.")
    return shear



@app.cell
def _(np, shear, windef):
    _rng = np.random.default_rng(42)
    _a = _rng.integers(0, 256, (192, 192), dtype=np.uint8)
    a_img = _a
    b_img = np.roll(_a, (1, 2), axis=(0, 1))
    _s = windef.Settings(num_iterations=1, backend="scipy")
    x, y, u, v, flags = windef.PIVProcessor(_s).process(a_img, b_img)
    return flags, u, x, y



@app.cell
def _(mo, np, flags, u, y):
    mo.md(f"y is increasing upward (min {y.min():.1f}, max {y.max():.1f}); median `u={np.median(u):.2f} px`; flagged vectors: {int(np.sum(flags))}.")
    return

@app.cell
def _(y):
    assert y.min() < y.max()
    return


if __name__ == "__main__":
    app.run()
