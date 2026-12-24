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
    # Seeded analytical flow: known shift, residual stats

    **Issue #394** — Explore a known displacement and report RMSE / P95 / bias.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    amp = mo.ui.slider(1, 6, value=3, step=1, label="Known shift in columns (u, px)")
    mo.md(f"Particles are shifted by `u={amp.value} px`; measure RMSE, P95 and bias.")
    return amp



@app.cell
def _(amp, np):
    _rng = np.random.default_rng(391)
    _a = _rng.integers(0, 256, (192, 192), dtype=np.uint8)
    a_img = _a
    b_img = np.roll(_a, (2, int(amp.value)), axis=(0, 1))
    return a_img, b_img

@app.cell
def _(a_img, b_img, windef):
    result = windef.PIVProcessor(windef.Settings(num_iterations=1, backend="scipy")).process(a_img, b_img)
    return result



@app.cell
def _(mo, np, result, amp):
    _x, _y, _u, _v, _f = result
    _err = _u - float(amp.value)
    mo.md(f"u-error: RMSE **{np.sqrt(np.mean(_err**2)):.3f} px**, P95 **{np.percentile(np.abs(_err), 95):.3f} px**, bias **{np.mean(_err):+.3f} px**.")
    return

@app.cell
def _(np, result, amp):
    _x, _y, _u, _v, _f = result
    assert np.sqrt(np.mean((_u - float(amp.value)) ** 2)) < 0.3
    return


if __name__ == "__main__":
    app.run()
