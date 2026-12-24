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
    # Dynamic exclusion of a bright object

    **Issue #400** — Change bright-object extent; compare dynamic exclusion grids between passes.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    extent = mo.ui.slider(16, 96, value=48, step=16, label="Bright object extent (px)")
    mo.md(f"Bright saturated object of {extent.value} px; `dynamic_masking_method='intensity'` excludes it.")
    return extent

@app.cell
def _(extent, np):
    _rng = np.random.default_rng(7)
    a_img = _rng.integers(0, 128, (192, 192), dtype=np.uint8)
    b_img = np.roll(a_img, (2, 3), axis=(0, 1))
    _e = int(extent.value)
    a_img[64:64 + _e, 64:64 + _e] = 255
    b_img[66:66 + _e, 67:67 + _e] = 255
    return a_img, b_img

@app.cell
def _(a_img, b_img, windef):
    import pathlib, tempfile
    from imageio.v3 import imwrite
    _tmp = pathlib.Path(tempfile.mkdtemp())
    _fa, _fb = _tmp / "a.png", _tmp / "b.png"
    imwrite(_fa, a_img)
    imwrite(_fb, b_img)
    _s = windef.Settings(num_iterations=1, dynamic_masking_method="intensity")
    _pa, _pb, _mask = windef.prepare_images(_fa, _fb, _s)
    result = windef.PIVProcessor(_s).process(_pa, _pb, image_mask=_mask)
    return result

@app.cell
def _(mo, np, result):
    _x, _y, _u, _v, _f = result
    mo.md(f"Grid {_u.shape}; flagged vectors: **{int(np.sum(_f))}**; masked (excluded) vectors: **{int(np.ma.count_masked(_u))}**.")
    return

@app.cell
def _(np, result):
    _x, _y, _u, _v, _f = result
    assert _f.shape == _u.shape
    assert np.ma.count_masked(_u) > 0
    return

if __name__ == "__main__":
    app.run()
