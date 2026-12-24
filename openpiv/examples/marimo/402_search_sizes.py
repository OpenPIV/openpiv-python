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
    # Implicit vs explicit search sizes on rectangular windows

    **Issue #402** — Compare implicit and explicit search sizes on rectangular windows in both shortcuts.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    search = mo.ui.slider(32, 64, value=48, step=16, label="search_area_size")
    mo.md(f"Explicit `search_area_size={search.value}` vs the implicit default (search = window) in `simple_piv`, rectangular window (32, 24).")
    return search

@app.cell
def _(np):
    _rng = np.random.default_rng(42)
    _a = _rng.integers(0, 256, (192, 192), dtype=np.uint8)
    a_img = _a
    b_img = np.roll(_a, (2, 3), axis=(0, 1))
    return a_img, b_img


@app.cell
def _(a_img, b_img, search):
    from openpiv import piv
    _implicit = piv.simple_piv(a_img, b_img, window_size=(32, 24), overlap=(16, 12), plot=False)
    _explicit = piv.simple_piv(a_img, b_img, window_size=(32, 24), overlap=(16, 12), search_area_size=int(search.value), plot=False)
    return _explicit, _implicit

@app.cell
def _(mo, np, _explicit, _implicit):
    mo.md(f"Implicit median (u, v) = **({np.median(_implicit[2]):.2f}, {np.median(_implicit[3]):.2f}) px**; explicit median = **({np.median(_explicit[2]):.2f}, {np.median(_explicit[3]):.2f}) px** (expected `3, -2`).")
    return

@app.cell
def _(np, _explicit, _implicit):
    for _r in (_explicit, _implicit):
        assert np.allclose([np.median(_r[2]), np.median(_r[3])], [3, -2], atol=0.15)
    assert np.allclose(np.median(_explicit[2]), np.median(_implicit[2]), atol=0.15)
    return

if __name__ == "__main__":
    app.run()
