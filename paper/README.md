# Reproducing the SoftwareX Manuscript and Benchmarks

## 1. Run Unit Tests and Benchmarks
From the repository root (with `openpiv` installed in editable mode or on `PYTHONPATH`):

```bash
pytest openpiv/test/test_meshfree_piv.py -v
python benchmarks/benchmark_meshfree_vs_grid.py
```

The benchmark script generates the synthetic comparison figures in `benchmarks/output/`:
- `cylinder_dense_wake_comparison.png`
- `high_dr_jet_comparison.png`
- `high_swirl_vortex_comparison.png`

## 2. Compile the LaTeX Manuscript
```bash
cd paper/figures
pdflatex algorithm_diagram.tex
cd ..
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
