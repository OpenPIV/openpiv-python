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
    # dt scaling and global_std outlier flags

    **Issue #395** — Vary dt in simple_piv; velocities scale as pixels per unit time.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    from openpiv import piv as _piv
    dt = mo.ui.slider(0.5, 4.0, value=1.0, step=0.5, label="dt")
    mo.md(f"`simple_piv` with `dt={dt.value}` and `global_std` validation.")
    return dt



@app.cell
def _(np):
    _rng = np.random.default_rng(42)
    _a = _rng.integers(0, 256, (192, 192), dtype=np.uint8)
    a_img = _a
    b_img = np.roll(_a, (2, 3), axis=(0, 1))
    return a_img, b_img

@app.cell
def _(a_img, b_img, dt):
    from openpiv import piv
    x, y, u, v, s2n = piv.simple_piv(a_img, b_img, plot=False, dt=float(dt.value), validation_method="global_std")
    return u, v



@app.cell
def _(mo, np, u, v):
    mo.md(f"Median velocity `u={np.median(u):.3f} px/time-unit`, `v={np.median(v):.3f}` (expected `3/dt, -2/dt`).")
    return

@app.cell
def _(dt, np, u, v):
    assert np.allclose(np.median(u), 3 / float(dt.value), atol=0.2)
    return


if __name__ == "__main__":
    app.run()
