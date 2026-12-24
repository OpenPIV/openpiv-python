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
    # One shared PIVProcessor, one or many passes

    **Issue #389** — Reuse a single processor object across pass counts against known motion.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    backend = mo.ui.dropdown(["auto", "scipy", "rust"], value="auto", label="Backend")
    backend
    return backend

@app.cell
def _(np):
    _rng = np.random.default_rng(42)
    _a = _rng.integers(0, 256, (192, 192), dtype=np.uint8)
    a_img = _a
    b_img = np.roll(_a, (2, 3), axis=(0, 1))
    shift = (2, 3)  # (rows, cols) -> v = -2 px, u = +3 px
    return a_img, b_img, shift

@app.cell
def _(a_img, b_img, backend, windef):
    _settings = windef.Settings(backend=backend.value)
    processor = windef.PIVProcessor(_settings)
    results = {}
    for _n in (1, 2, 3):
        _settings.num_iterations = _n
        results[_n] = processor.process(a_img, b_img)
    return results

@app.cell
def _(mo, np, results, shift):
    _lines = []
    for _n, _r in sorted(results.items()):
        _lines.append(f"- {_n} pass(es): grid {_r[2].shape}, median (u, v) = ({np.median(_r[2]):.2f}, {np.median(_r[3]):.2f}) px")
    mo.md("Expected (u, v) = (3, -2) px for every pass count:\n" + "\n".join(_lines))
    return

@app.cell
def _(np, results, shift):
    for _r in results.values():
        assert np.allclose([np.median(_r[2]), np.median(_r[3])], [shift[1], -shift[0]], atol=0.15)
    return

if __name__ == "__main__":
    app.run()
