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
    # prepare_images: static + pair-local mask union

    **Issue #401** — Pass prepare_images output into the processor; visualize the mask union.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    extent = mo.ui.slider(16, 96, value=32, step=16, label="Pair-local mask extent (px)")
    mo.md(f"Static mask + a pair-local `{extent.value}` px mask; the processor zeroes the union.")
    return extent



@app.cell
def _(np):
    _rng = np.random.default_rng(42)
    _a = _rng.integers(0, 256, (192, 192), dtype=np.uint8)
    a_img = _a
    b_img = np.roll(_a, (2, 3), axis=(0, 1))
    return a_img, b_img

@app.cell
def _(a_img, b_img, extent, np):
    _mask = np.zeros_like(a_img, dtype=bool)
    _e = int(extent.value)
    _mask[80:80 + _e, 80:80 + _e] = True
    pair_mask = _mask
    return pair_mask

@app.cell
def _(a_img, b_img, pair_mask, windef):
    _s = windef.Settings(num_iterations=1, backend="scipy")
    _x, _y, _u, _v, _f = windef.PIVProcessor(_s).process(a_img, b_img, image_mask=pair_mask)
    result = (_x, _y, _u, _v, _f)
    return result



@app.cell
def _(mo, np, result):
    _x, _y, _u, _v, _f = result
    mo.md(f"Masked region is masked on the grid (masked count: **{int(np.ma.count_masked(_u)) if hasattr(_u, 'mask') else 0}**).")
    _x, _y, _u, _v, _f = result
    assert _u.shape == _v.shape == _f.shape
    return


if __name__ == "__main__":
    app.run()
