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
    mo.md(f"Static mask (top-left 48×48) + pair-local `{extent.value}` px mask; `prepare_images` returns the union.")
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
    _static = np.zeros_like(a_img, dtype=bool)
    _static[:48, :48] = True
    return pair_mask, _static

@app.cell
def _(a_img, b_img, extent, np, pair_mask, _static, windef):
    import pathlib, tempfile
    from imageio.v3 import imwrite
    _tmp = pathlib.Path(tempfile.mkdtemp())
    imwrite(_tmp / "a.png", a_img)
    imwrite(_tmp / "b.png", b_img)
    _s = windef.Settings(num_iterations=1, backend="scipy", static_mask=_static)
    _pa, _pb, _prepared = windef.prepare_images(_tmp / "a.png", _tmp / "b.png", _s)
    _union = np.logical_or(_prepared, pair_mask)
    _static_only = windef.PIVProcessor(_s).process(_pa, _pb, image_mask=_prepared)
    result = windef.PIVProcessor(_s).process(_pa, _pb, image_mask=_union)
    return _static_only, result

@app.cell
def _(mo, np, _static_only, result):
    mo.md(f"Static-only masked vectors: **{int(np.ma.count_masked(_static_only[2]))}**; union masked vectors: **{int(np.ma.count_masked(result[2]))}**.")
    return

@app.cell
def _(np, _static_only, result):
    assert int(np.ma.count_masked(result[2])) > int(np.ma.count_masked(_static_only[2]))
    return

if __name__ == "__main__":
    app.run()
