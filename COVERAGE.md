# Reproduction coverage

For the plain-background grids, install Ghostscript (`gs`). For PDF pixel comparisons, install Poppler (`pdftoppm`). The single-model plots need only the Python dependencies. Use PyTorch 2.7.1 for estimator tests.

[The numerical index](registry.json) gives each paper location, result ID, function, precision and printed target. [The figure index](figures.json) gives the LaTeX label, builder, input files and reference hash. The code checks the displayed precision of numbers and compares figure files byte for byte, falling back to identical pixels at 300 dpi. Figures drawn before the paper's 2026-12-12 type standard are drawn at their original sizes and then re-lettered by [the same step the paper used](tools/lettering.py) (`"lettering": true` in the index); the comparison follows it.

## What the checks establish

The numerical registry covers 301 comparisons across 32 groups. The 43 figure recipes produce 45 PDF assets including two text overlays. The two remaining images are supplied PNGs. The full figure command checks their hashes separately.

- `headline` assembles the six guided iMF-XL/2 examples from the saved starting and final images. To run the search from noise, follow the [Figure 3 instructions](README.md#generate-the-images-in-figure-3).
- `noise-toy` uses the recorded maps for the tree-shaped distribution and Euler-20 inversion scores on matching noises. Colors show each score’s percentile on the noise plane.
- `conditioning-surfaces` redraws an illustration from the author's original projection. The original 3D model is unavailable.
- Appendix E uses [spoon and carrot images](data/formation) supplied with the manuscript. The lock-in curves use decile values transcribed from an image. The original formation runs and per-noise lock-in times are unavailable.

## Saved measurements

| Paper section | Inputs and calculation |
|---|---|
| Model scale and training | SiT checkpoint summaries for the 500k vs 2M comparison. |
| Noise selection | Rows in the selection archives are ImageNet classes. Within each row we rank the same 100 noises per score. The guided SiT score bank uses noise ID order. We restore class order before pairing with distances and WebP sizes. The two-class example uses 1,000 noises per class. |
| One-step iMF | Eight output probes supply JE for selection. The identity comparison pairs forward JE and deviation estimates on the same probes. The paired interval resamples 1,000 classes with replacement 10,000 times. |
| Drifting | For each class, average CLIPScore over one axis of the 10 by 10 design, divide the variance of these means by total within-class variance, then average the fractions. The rank comparison uses 4,000 individual code swaps per model. |
| Sampling steps | Shortcut uses 10,000 matched noises per model with deciles fixed at one step. The interval resamples whole classes. SiT and iMF use recorded decile means. FID gains use saved FIDs. |
| D.1 | Cutoffs always use reproduced SiT-B FID. Held-out checks use the matched 20 and the original 13 models in [Xu et al., Table 1](https://arxiv.org/abs/2603.05630). The smaller cohort has 12 published SiT-B outcomes. Fixed references use 21 encoders below the cutoff of 60. CKA averages seven references and twelve blocks. |
| D.2 | Twenty encoder rows supply decoder and generator measurements. The check computes partial Spearman from pairwise rank correlations independently of the plotting code’s residual regression. |
| D.3–D.4 | Per-cut measurements for WordNet, permuted labels and three learned hierarchies. |

The blind background counts, bucket FIDs and diagnostic bounds come from saved judgments or summaries in the release. They cannot establish fresh model measurements. A figure match establishes the rendering from its declared inputs. It does not certify training, sampling or the accuracy of the original labels.

## Weight sensitivity in the guided SiT plot

Run `python make_figures.py noise-heuristics-guided-100k` to redraw the plot from saved group statistics. [scores.npz](data/guided100k/scores.npz) contains one `weight_sensitivity` per noise. No model download is needed for either file.

The [FID Lottery](https://kyutai.org/fid-lottery/) checkpoints are public on [Hugging Face](https://huggingface.co/nicolas-dufour/fid-lottery/tree/2803ed34a946d7aa64e0d029262e09b00c058164) (revision `2803ed34`; files and hashes in [CHECKPOINTS.md](CHECKPOINTS.md#fid-lottery-sit-models)). To measure the score again, use the SiT-B/2 checkpoints at 400,000 training steps. Generate the images being judged with seed 96531. For each of the same 100,000 noises and class labels, run the other 24 models with 20 Euler steps and guidance scale 2. Their training seeds are

```
3279 3479 3906 4166 11396 12281 13435 14593 18290 28658 29257 30496
32099 36049 55303 66238 71483 73564 77398 78908 83811 88697 97081 97197
```

For each noise, take the population variance across models at each final latent coordinate and average over the 4,096 coordinates. Equivalently, sum the 276 squared distances between pairs of final latents and divide by `24**2 * 4096`. The paper compares the lowest and highest fifths within each class. The release includes the scores and group statistics. The original weights and pairwise distances are external.

## Measurement checks

`from lipdiff.je import je` gives the normalized estimate in the paper. Call `je(model, z)` on a batch of independent samples. For per-probe values, checkpointed sampler steps, forward-mode probes or intermediate tensors, see [the experiment API](lipdiff/estimators.py). Its `.energy` is the raw sum, before division by output dimension. The old imports of `jacobian_energy` and `jacobian_energy_taps` still work.

- [JE](lipdiff/je.py) is tested against exact small Jacobians. [SiT-XL/2 replay](measure/je_spotcheck/retained/verdict.json) used 100 of 10,000 noises at CFG 1 and 4. The ranks matched. Median relative per-probe differences were about 0.00001 and 0.00006.
- [Pixel path stretch](measure/path_stretch_on_pixels/README.md) includes the recorded WordNet replay at 25 conditions and the retained learned hierarchies.

Fresh measurements require external checkpoints, training images or cached features. Only the items in the two indexes have automated comparison targets.

## Regenerating the SiT measurements table

The [two sweeps](figure_sources/README-size-guidance.md) include all 800,000 output-probe energies. The optional CSV exports are generated from the NPZ archives. Their hashes let you check the exports without storing a second copy of the same observations.
