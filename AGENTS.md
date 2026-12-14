# Working on the reproduction

Run commands from the repository root with Python 3.11. Install `requirements.txt` and use `python reproduce.py` for the CPU check. Plot comparisons require Poppler. The two plain-background grids also use Ghostscript. Run `python -m pytest -q -rs` for the checks. Install PyTorch 2.7.1 to include the optional estimator tests.

- Find a printed result by its ID or section in `registry.json`. Its `compute` field names a function in `jepaper/results.py`. Check one with `python reproduce.py ID`.
- Run `python make_figures.py --list` for every figure and its available choices. A selection writes a PDF and CSV. Only a full build verifies the paper asset. Find figures by LaTeX label in `figures.json`. Run `python make_figures.py ID` to build from the declared files in a clean directory. Outputs go to `out/figures/`.
- Treat `data/` as measurements and `reference/paper/` as comparison targets. Never use a target as the input to a reconstruction. Update expected values from the paper independently of the calculation.
- Keep GPU measurement separate from CPU reproduction. See [coverage](COVERAGE.md) before reporting what a check proves.
