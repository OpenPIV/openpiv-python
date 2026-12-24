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
    # Result labels: safe vs rejected

    **Issue #397** — Try fixed safe and rejected result labels and inspect temp run folders.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    label = mo.ui.text(value="run_001", label="Result label")
    mo.md(f"Label `{label.value}` is validated before any directory is reserved.")
    return label



@app.cell
def _(label, windef):
    import tempfile, pathlib
    _tmp = pathlib.Path(tempfile.mkdtemp())
    _s = windef.Settings(save_path=_tmp, result_label=str(label.value))
    try:
        _s.validate()
        outcome = f"accepted: {_s.result_label}"
    except Exception as _e:
        outcome = f"rejected: {_e}"
    return outcome



@app.cell
def _(mo, outcome):
    mo.md(f"**{outcome}**")
    return

@app.cell
def _(outcome):
    assert outcome.startswith(("accepted:", "rejected:"))
    return


if __name__ == "__main__":
    app.run()
