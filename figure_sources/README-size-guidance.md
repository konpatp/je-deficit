# Figure6: training, size, guidance and SiT correction

Stable figure label: `fig:size-guidance`. Output: `figures/size_guidance.pdf`.
The new blue trail contains completed SiT-XL/2 K0–4 measurements, each10K
paired inputs at100 total generation NFEs. SiT-REPA remains in progress and
has no provisional point in this figure. Existing families retain the exact
plot inputs from paper revision b491378.

## Plot from the minimal inputs (CPU only)

Use Python3.11 or later and an isolated environment:

```sh
python -m pip install -r figure_sources/requirements-size-guidance.txt
python make_figures.py size-guidance
```

This writes PDF/SVG/PNG, records hashes, and refreshes the source-only block
at the end of `main.tex`. The single-column width remains3.4 inches. The
existing presentation reveal PDFs are preserved; the registered command
passes `--paper-only`. Direct plotting is also available:

```sh
python figure_sources/size_guidance_correction.py --paper-only --output figures
```

## Raw measurements and complete CSV

`figure_sources/raw/size-guidance/sit-k0-4-10k-raw.npz` contains all50K
sample-condition observations and400K unnormalized output-probe squared
norms. `sit-k0-4-10k-raw.csv.gz` is a human-readable table with one row per
(K,input), including every probe norm, JE, nearest-neighbor DreamSim distance,
nearest training-reference ID, class ID and paired gain versus K0. The IDs,
labels and actual probe realization are shared across K. `manifest.json`
records dimensions, units, source/checkpoint/cohort/reference identities and
file hashes. `sit-summary.json` retains all measured point statistics and CIs.
`baseline-retained-points.json` retains the earlier families' plotting data;
it is not represented as their per-noise measurement archive.

Rebuild every SiT point and its confidence interval from the raw scalar data,
and optionally regenerate the complete CSV:

```sh
python figure_sources/size_guidance_data.py \
  --output-data figure_sources/data/size-guidance-correction.json \
  --csv figure_sources/raw/size-guidance/sit-k0-4-10k-raw.csv.gz
python make_figures.py size-guidance
```

The helper checks every measurement file hash and requires the rebuilt point
statistics/CIs to agree with the retained analysis. It never invents missing
conditions. It uses native-latent JE = mean of8 squared output VJP norms/4096,
then the median over10K inputs; y is mean exact nearest-neighbor DreamSim to
all1,281,167 ImageNet training images. Point CIs resample noises within each
of1000 fixed classes (ten noises/class,2000 draws, seed202611131698).
Generation used deterministic Euler ODE, CFG1, exactly100 total model NFEs,
FP32 output VJP8, TF32 off, native batch32/probe-chunk8 and the same frozen VAE.

The full initial-noise/probe arrays, lossless images, endpoint latents and
VJP vectors remain preserved in the private research experiment. The portable
paper package contains all per-noise/per-probe scalar measurements needed to
rebuild this figure. Generating new images or remeasuring derivatives needs
the evaluation code and model weights; plotting this package does not.

The earlier command `python figures/size-guidance/build_size_guidance.py` now
delegates to the same registered generator. The former baseline data remain
retained as historical inputs; the registered JSON is the current rendering input.

## Coauthor and agent editing map

- Blue line/color, marker size and K-label positions: `CORRECTION TRAIL` in
  `size_guidance_correction.py` (`CORRECTION_COLOR`, endpoint offsets).
- Existing families: `C`, `DARK`, `OFF`, `SHORT_TRAIN`.
- Column size, axes and legend: `figsize`, `subplots_adjust`, legend creation.
- Point measurements: `data/size-guidance-correction.json`; keep numbers fixed
  for appearance-only edits, and use the raw-data helper for verification.

The Figure6 caption includes the correction-trail definition and10K sample
count, explicitly approved by the author on2026-11-14.

## Split Figure 6: `size_guidance_split.py`

Two side-by-side panels, two designs (A by intervention, B by family), one visual language, owned in the script:

| channel | encodes |
|---|---|
| colour | model family: SiT orange, iMF blue, GAT purple, Drifting red |
| line style | intervention: solid = training longer; long dash = CFG; dash-dot = truncation; dotted = correction; dash-dot-dot = sampling steps (5 to 50, darker = more); a further dash is reserved for autoguidance (`INTERVENTION["autoguidance"]`, not drawn yet) |
| darkness | later or stronger along a trail (checkpoint, CFG scale, step count, correction count) |
| dot area | model size (area ~ sqrt(parameters), `dot_area`) |

Run: `python figure_sources/size_guidance_split.py` (outputs `figures/size_guidance_by_{intervention,family}[_stacked].pdf/.png`; `_stacked` = one column wide, panels stacked, each with its own x range). Labels are hand-placed in
`size_guidance_split_labels.py` (points from the label's own dot, no leader lines); a design/width with no table there is not drawn.
To add a SiT autoguidance trail: append a series with `kind="autoguidance"` in `load()` and map it in `KIND_STYLE`.

## SiT training checkpoints (2026-11-15)

The registered paper output is now `figures/size_guidance_by_intervention_stacked.pdf`,
rendered by `size_guidance_split.py`. The top panel includes completed
SiT-B/2 checkpoints at 500k, 1M, 1.5M and 2M, and SiT-S/2 at 500k, 1.5M and 2M.
No incomplete S/2 1M quality result is included. All use 50 Euler sampling steps
and no guidance; x is median per-input JE, y is mean nearest-neighbor DreamSim.
`data/sit-training.json` retains the new measurements and source CSV hashes;
`raw/size-guidance/sit-training-je.npz` retains all 10K per-input JE values per
new checkpoint. Recompute each median with `numpy.median` on its `raw_key`.
The 2M endpoints remain in `data/sit-jorge.json`.
Run `python make_figures.py size-guidance` to regenerate the paper
asset and synchronize the source-only appendix. Labels and axis ranges remain
in `size_guidance_split_labels.py`.

## Released SiT-XL/2 CFG sweep (2026-11-16)

The lower panel now also contains the public original SiT-XL/2 at CFG
1,1.5,2,3,4;each point has10K paired observations and20 actual Euler steps.
The source,complete raw scalar archive,CSV,normalization rules and CPU-only
rebuild commands are documented in `README-size-guidance-xl-cfg.md`. The public
checkpoint and its paired noise cohort differ from the existing correction
pair and Jorge2M runs;the trail is labeled `CFG (released)` and has no connector
to either of those base points. The same source-only appendix block includes
the new helper,minimal input,instructions and raw-file references.
