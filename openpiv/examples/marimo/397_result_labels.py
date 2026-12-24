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
    mo.md(f"Validating the typed label plus known-good and known-bad labels through `save_folder_suffix`.")
    return label

@app.cell
def _(label, windef):
    _cases = {"run_001": True, "a/b": False, r"a\\b": False, ".": False, "..": False, "C:label": False}
    _cases[str(label.value)] = None  # filled below
    outcomes = {}
    for _name in _cases:
        try:
            windef.Settings(save_folder_suffix=_name).validate()
            outcomes[_name] = True
        except ValueError:
            outcomes[_name] = False
    return outcomes

@app.cell
def _(mo, outcomes):
    mo.md("\n".join(f"- `{_k}`: {'accepted' if _v else 'rejected'}" for _k, _v in outcomes.items()))
    return

@app.cell
def _(outcomes):
    assert outcomes["run_001"] is True
    assert all(outcomes[_k] is False for _k in ("a/b", r"a\\b", ".", "..", "C:label"))
    return

if __name__ == "__main__":
    app.run()
