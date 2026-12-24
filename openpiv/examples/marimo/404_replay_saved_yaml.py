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
    # Mutate settings, replay saved YAML

    **Issue #404** — Mutate the original settings and mask, replay the saved YAML, compare.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    passes = mo.ui.slider(1, 2, value=1, label="Passes")
    mo.md(f"Save settings (with a static mask), mutate the in-memory copy, reload from YAML, and process the same pair with both.")
    return passes

@app.cell
def _(np):
    _rng = np.random.default_rng(42)
    _a = _rng.integers(0, 256, (192, 192), dtype=np.uint8)
    a_img = _a
    b_img = np.roll(_a, (2, 3), axis=(0, 1))
    return a_img, b_img


@app.cell
def _(a_img, b_img, passes, np, windef):
    import copy, tempfile, pathlib
    _mask = np.zeros((192, 192), dtype=bool)
    _mask[:32, :32] = True
    _s = windef.Settings(num_iterations=int(passes.value), backend="scipy", static_mask=_mask)
    _path = pathlib.Path(tempfile.mkdtemp()) / "settings.yaml"
    _s.to_yaml(_path)
    _saved = copy.deepcopy(_s)
    _s.num_iterations = 99
    _s.static_mask[:] = False  # mutate the saved mask in place
    reloaded = windef.Settings.from_yaml(_path)
    _before = windef.PIVProcessor(_saved).process(a_img, b_img)
    _after = windef.PIVProcessor(reloaded).process(a_img, b_img)
    return _after, _before, reloaded

@app.cell
def _(mo, np, passes, reloaded, _after, _before):
    mo.md(f"Reloaded `num_iterations={reloaded.num_iterations}` (saved value, not mutated `99`); masked vectors before **{int(np.ma.count_masked(_before[2]))}**, after **{int(np.ma.count_masked(_after[2]))}**.")
    return

@app.cell
def _(passes, np, _after, _before, reloaded):
    assert reloaded.num_iterations == int(passes.value)
    assert int(np.ma.count_masked(_after[2])) == int(np.ma.count_masked(_before[2]))
    assert np.allclose(np.median(_after[2]), np.median(_before[2]), atol=1e-9)
    return

if __name__ == "__main__":
    app.run()
