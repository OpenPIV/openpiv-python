# Reproducing the JOSS Paper and Benchmarks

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

## 2. JOSS Manuscript (`paper/paper.md` and `paper/paper.bib`)
The manuscript follows the [Journal of Open Source Software (JOSS)](https://joss.theoj.org/) format (`paper/paper.md`, `paper/paper.bib`, and `paper/figures/`).

To preview locally with Docker (`openjournals/inara`):
```bash
docker run --rm --volume $PWD/paper:/data --user $(id -u):$(id -g) --env JOURNAL=joss openjournals/inara
```
