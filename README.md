# The Jacobian Energy Deficit in Generative Modeling

**[Read the paper and appendix (PDF, 43 pages)](paper.pdf?raw=1)** · Preprint · December 14, 2026

Recompute the paper’s numerical results and redraw its figures from saved measurements. The checks run on CPU without ImageNet or model downloads.

**[Read the JE estimator](lipdiff/je.py)** or run `python lipdiff/je.py` with PyTorch. The example doubles every coordinate, so each sample has energy 4.

## Reproduce the paper

Use Python 3.11 in a fresh environment. Install Poppler for PDF comparisons (`pdftoppm`).

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

For one result, try `python reproduce.py d2-fid-controls`. For one figure, run `python make_figures.py path-stretch-fid` and open `out/figures/`. Omit the figure ID to build all registered figures.

[Coverage and data](COVERAGE.md) lists what each check establishes and what remains unverified. For the estimator tests, install PyTorch 2.7.1 and run `python -m pytest -q`.

Konpat Preechakul · [MIT license](LICENSE) · Bundled fonts retain their own licenses.
