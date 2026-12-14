APPENDIX D.2: DECODER--GENERATOR COMPARISONS

Rebuild all four scatter figures from the paper root in lipdiff:
  python figure_sources/d2_figures.py --output figures
Rebuild the qualitative path diagram:
  python figure_sources/d2_geometry.py --output figures
Reproduce the numerical table body without modifying supplement.tex:
  python figure_sources/d2_figures.py --output figures --table-output /tmp/d2-fid-sources.tex

Registered entry points:
  python make_figures.py decoder-generator-on-policy-je
  python make_figures.py decoder-generator-on-policy-stretch
  python make_figures.py decoder-generator-inception-je
  python make_figures.py decoder-generator-pixel-je
  python make_figures.py decoder-generator-geometry

Only bundled scalar inputs in data/d2-measurements.json are needed. No training
data, checkpoints, model inference, or original-machine paths are used. The
diagram uses illustrative coordinates in d2_geometry.py, not measurements.
Dependencies: requirements-d1.txt (NumPy, SciPy, Matplotlib, FontTools). CMU fonts
and their license are bundled under fonts/.

Editable controls in d2_figures.py:
- WIDTH, HEIGHT, AXES_PT, COLORBAR_PT: native printed layout and panel positions.
- COHORTS: reproduced B/XL FID controls, selected separately at FID < 60 (21/24).
- COMPARISONS, RAW_TICKS, ENCODER_NAMES: labels, ticks, selected model callouts.
  Every encoder in a cohort is plotted; callouts identify four examples.
- render(): raw log-coordinate OLS, adjusted rank-residual fits, shared ranges.
- fid_source_table(): raw/adjusted correlations for reproduced and published FID.
The corresponding published FID < 60 cohorts contain 20/22 encoders. Different
sources have different availability and selection; no published FID is imputed.
Reproduced FID uses 10K samples, B Heun-48 / XL SDE-250; published FID uses 50K.

All generator sensitivities and generated paths are SiT-B Heun-48 without CFG;
B/XL figure rows identify the FID reference only. XL FID is an alternative
representation-quality reference. Decoder pointwise JE uses encoded real images.
Partial Spearman is the correlation of metric-rank OLS residuals on an intercept
and corresponding FID ranks, without reranking the residuals. Each cohort's
ranks are recomputed after selection. Figures and table verify correlations
against expected reproduced/published statistics bundled in the scalar input.

Generated paths: 64 fixed-class Gaussian arcs, 33 nodes, unresolved numerical
refinement flags retained. Generator and on-policy decoder stretch share latent
path length in opposite ratio positions; their comparison is a decomposition
diagnostic. Pointwise JE averages four Gaussian probes before taking the median
across inputs and normalizes by input dimension.

Editable diagram controls: WIDTH/HEIGHT, AXES, NOISE/LATENT/OUTPUT coordinates,
neighbor paths, probes(), and render() labels/colors. The native text-width
diagram shows corresponding generated paths, a straight real-neighbor latent
connection and its decoded path, plus local generator and decoder JE probes.
The native one-column scatter plots retain the D.1 font roles, FID palette,
dimension marker areas, 2x2 raw/adjusted layout, and shared ranges down columns.
