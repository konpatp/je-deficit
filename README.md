# JE deficit: reproduction code

This repository reproduces the figures listed in `figures.json` and the printed results listed in `registry.json` of the
Jacobian-energy (JE) paper, together with the JE estimator and the measurement code behind them. Each one is rebuilt from
released code and saved measurements and checked against the paper as printed. Other results will be added as they pass
the same checks.

## What is here

| Part | What it reproduces | How it is checked |
|---|---|---|
| `lipdiff/je.py` | The JE estimator: $\mathrm{JE}(z) = \lVert J(z)\rVert_F^2 / d$, estimated with 8 Rademacher probes. It can use one pass, or per-step VJPs through a multi-step sampler | `pytest tests/test_je.py` compares every mode with the exact Jacobian on CPU (about 30 s) |
| `make_figures.py`, `figures.json`, `figure_sources/` | Paper figures, redrawn from saved measurements | Each figure is built in an empty directory that holds only its declared files and an empty home directory. The result must equal the paper's PDF in `reference/paper/`, byte for byte or pixel for pixel at 300 dpi |
| `reproduce.py`, `registry.json`, `data/` | Numbers printed in the text and tables | `python reproduce.py` recomputes each value and compares it at the printed precision |
| `measure/` | The GPU measurement code behind the saved data | Spot-checks: we reran a 1% slice on a GPU and compared it with the saved per-sample values. The receipts are in each `retained/` folder |

## Quick start

```bash
pip install numpy scipy matplotlib torch pytest   # poppler (pdftoppm) is needed for the pixel comparison
pytest tests/              # minimal test: estimator, every registered number, one figure (about a minute)
python reproduce.py        # every registered number
python make_figures.py     # every registered figure, into out/figures/ (about ten minutes on a CPU)
```

Figures use the Computer Modern Unicode fonts bundled in `figure_sources/fonts/`, which are under the SIL Open Font License.

## Spot-checks

A full rerun of every measurement costs thousands of GPU hours. Instead, we reran a fraction of the inputs with the code in
`measure/` and compared the results with the saved values:

- **Path stretch on pixels** (`measure/path_stretch_on_pixels/`): the WordNet hierarchy at 25 conditions. Replayed value:
  64.2325, identical to the saved value (`retained/spotcheck-wordnet-replay.json`).
- **Latent JE of the released SiT-XL/2** (`measure/je_spotcheck/`): 100 of 10,000 noises at CFG 1 and at CFG 4, with the
  recorded seeds. The median per-probe relative difference is $10^{-5}$ and $6\times10^{-5}$, and the noise ranking is
  identical (`retained/verdict.json`).

The measurement scripts read inputs that are too large to include here: ImageNet, model checkpoints and cached
intermediate images. They take these locations as arguments. `measure/path_stretch_on_pixels/frozen/` keeps the original
measurement code and protocol as they were run; local paths in it are replaced by `<cluster path>`.

## Author and license

Konpat Preechakul. Code is released under the MIT License (`LICENSE`); the bundled fonts keep their own license.
