EIGHTEEN TWO-DIMENSIONAL DISTRIBUTIONS: REPRESENTATIONS, AMPLIFICATION, AND GENERATION

These paper figures reuse completed measurements from the analytic-
representation study. No new training or amplification measurement is needed.
Three grid pages and a distribution-specific summary are provided as PNG/vector PDF
assets, with the complete compact rendering inputs bundled alongside them.

COMPARISON

For each fixed distribution, compare seven exact invertible encodings of the same
data. Each encoding is centered and scalar-normalized to training-bank RMS
radius sqrt(2); its decoder is its exact inverse. Thus there is no reconstruction
error. The representations are identity, quadratic bends of strengths 0.5 and
1.5, sine shear, radial twist, componentwise sinh, and anisotropic rescaling.
An additional rotation control is present in the original study but is not
one of the seven ranked encodings. The grid panels display the output
distribution and all seven latent representations, with colors tracking paired points.

The 18 distributions span Gaussian/cluster laws, grids, nested clusters, ring/arcs,
moons, spiral, square, checkerboard, cross, pinwheel, flower, ellipses, triangle,
and two rings. These are smooth Gaussian mixtures shaped like these
objects, rather than ideal zero-thickness curves or uniform polygon densities.
The six distributions framed in purple were originally held out from discovery.
The separate tree-conditioning study contributes no points to these figures.

ONE FIXED PRETRAINING SCORE

The x-axis is decoder/random/rms for every distribution and both generator sizes:
  s(a,b) = sqrt(2) * sum_j ||D(z[j+1])-D(z[j])|| / ||b-a||,
  S = sqrt(mean_pairs s(a,b)^2).
The z[j] are nine evenly spaced nodes along a straight latent segment from
a to b. Each bank contains 256 queries, randomly paired with another true
latent sample from the same 4,096-point bank. Three independent stored path
banks are averaged to produce S. Horizontal whiskers span these three banks.

This is normalized path stretch with F=D: the decoder only, no learned output
feature map. The distributions' native coordinates define the output geometry.
It uses random-pair paths and an RMS summary, whereas the main ImageNet
configuration uses nearest-neighbor paths and a median. The decoder-only
variant was an existing specified baseline, chosen globally for this
exploratory presentation. It was not selected separately for each distribution;
these figures are not a new independent validation of a selected best rule.

MEASURED ERROR AMPLIFICATION (LEFT SCATTER)

This reuses a diagnostic of the trained flow models' latent-estimation errors.
At the original noisy queries, z_hat=x_t-t*v_theta(x_t,t), and mZ is the
numerically estimated conditional latent mean E[Z|x_t]. Define
  L = E ||z_hat-mZ||^2 / 2,
  A = E ||D(z_hat)-D(mZ)||^2 / 2,
using the saved time/query integration weights. Average A and L over the
three model seeds, then form K=2*A/L. The factor 2 is the common squared latent
radius. K measures decoded squared error per relative latent squared error.

The y-axis is K; the predictor is S, measured before training. K is a
posttraining mechanism diagnostic, not another pretraining score or the
final sample-quality metric. This is distinct from the earlier small
Gaussian/bent controlled experiment that injected a fixed 2% perturbation.
The figure reports rank association, not a calibrated formula equating S to K.

ACTUAL GENERATOR QUALITY (RIGHT SCATTER)

The y-axis is final decoded squared sliced-Wasserstein error (SW2) in the
common output coordinates, averaged over three model seeds. This is the
actual sampled-generator quality outcome, not the amplification ratio.
The saved final evaluation uses 32,768-point QMC samples and 128 projections.
All source final sampler-refinement checks meet their recorded tolerance.

Training uses 65,536 paired samples, 10,000 updates, batch size 256,
learning rate 0.001, and model seeds 11, 23, 37. Architectures are width 32 /
two blocks and width 64 / three blocks. Data, model family, optimizer, update
budget, and paired random training inputs are held fixed across encodings
within each architecture. The two architecture sizes are not matched to
each other in FLOPs. There are 18*7*2*3 = 756 ranked trained models.

READING THE FIGURES

Every scatter ranks seven encodings of one fixed output distribution, with
separate Spearman correlations for the smaller and larger architecture.
It does not pool differences in difficulty across distributions. In the scatter plots, color denotes
encoding and marker shape denotes architecture. Vertical whiskers span the
three model seeds; they are not confidence intervals. K is the ratio of mean
errors, rather than the mean of the three seed ratios.

Mean within-distribution Spearman over all 18 distributions:
                         smaller      larger
  amplification K          0.9524      0.9048
  final generation SW2     0.7063      0.7063

All distribution-specific correlations are positive. Amplification is more
consistently ranked overall; individual distributions can have stronger generation
than amplification associations. These results support decoder sensitivity
as a useful component of fixed-budget representation quality. Amplification
and latent approximation accuracy are distinct factors: strong amplification
prediction does not require stretch to explain every source of generator
error. The figures do not identify dimensionality as the cause of differences
between the two-dimensional distributions and ImageNet.

NUMERICAL FLAG

Square/radial-twist retains the original conditional-mean resolution flag
for both architecture sizes. These two amplification points have stars;
they are not removed. Their recorded K sensitivity ranges are in
data/plotted_points.csv (approximately 4.07--7.59 and 5.67--10.58).
Those ranges are numerical sensitivity diagnostics, not confidence intervals
or guaranteed bounds relative to the exact conditional mean.

EDITABLE PAPER FIGURES

From the repository root, draw the three distribution grids and the summary for Figure 28:
  python figure_sources/toy_stretch.py
Or rebuild and check one registered figure:
  python make_figures.py toy-stretch-grid-1
  python make_figures.py toy-stretch-grid-2
  python make_figures.py toy-stretch-grid-3
  python make_figures.py toy-stretch-summary

Requirements: NumPy, Matplotlib, fonttools; tools/paper_fonts.py and the bundled
CMU fonts. No GPU, checkpoint, original run path, or pandas is needed.

The source keeps layout, labels, colors, axis limits, and panel controls near
the top. measurements.json holds frozen displayed statistics and the original
configuration. samples.npz holds paired visualization points (first 1,024 of
the saved 2,048 are displayed). provenance.json records source SHA256 hashes.

Grid pages each contain six distributions. Each distribution and its seven representation
clouds form a compact 2-by-4 block, read across the top row and then the bottom
row; the two wider measured-error scatter plots sit beside that block. The
dashed lines fit log(y) against log(x)
separately for each architecture, using the seven displayed means; they are
descriptive in-sample fits, not forecasts or an additional validated predictor.
The summary's long/short vertical dashes mark mean/median Spearman correlations
across distributions, separately for the two architecture sizes.
