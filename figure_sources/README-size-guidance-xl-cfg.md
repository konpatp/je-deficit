# Figure7: released SiT-XL/2 CFG trail

Stable label: `fig:size-guidance`. Paper asset:
`figures/size_guidance_by_intervention_stacked.pdf`.

The lower panel adds the public original SiT-XL/2 checkpoint at CFG
1,1.5,2,3,4,each with10,000 class-balanced paired noises. Its tag says
`CFG (released)`. It is drawn as its own five-point trail. It is not connected
to the separately trained SiT-XL/2 correction pair's K0 point or used as a
controlled comparison of model sizes against Jorge's2M/seed3279 checkpoints.
The new noise cohort is shared within this sweep;it differs from those other
SiT experiments.

## Plot on a CPU

From the paper repository root:

```sh
python -m pip install -r figure_sources/requirements-size-guidance.txt
python make_figures.py size-guidance
```

This writes the registered PDF,PNG,SVG and presentation reveal PDFs,and
refreshes the source-only comments at the very end of the appendix.
No GPU,checkpoint,ImageNet cache or original H100 path is needed.

## Rebuild the five points and the complete raw CSV

```sh
python figure_sources/size_guidance_xl_cfg_data.py \
  --output-data figure_sources/data/sit-xl-cfg.json \
  --csv figure_sources/raw/size-guidance/sit-xl-cfg-10k-raw.csv.gz
python make_figures.py size-guidance
```

The helper verifies the original archive SHA256,50K complete class-balanced
sample identities,400K finite probe energies,eight-probe means,and every
retained summary statistic. It preserves all measured observations.

`raw/size-guidance/sit-xl-cfg-10k-raw.npz` contains:

| Array | Shape | Meaning |
|---|---|---|
| cfg | 50000 | CFG1,1.5,2,3,4,each repeated10000 times |
| ids | 50000 | ids0..9999 within each scale |
| labels | 50000 | ImageNet class,id modulo1000;ten noises/class |
| JE_per_dim | 50000 | Mean of the eight probe energies |
| probe_energy | 50000×8 | Each `||J^T r||^2 /4096`,already normalized |
| DreamSim_NN | 50000 | Exact nearest-training-image DreamSim distance |
| nearest_reference_id | 50000 | Nearest row in the full1,281,167-image bank |

The CSV contains every array as scalar columns. Probe energies in this new
archive are already divided by4096;do not divide them again. This differs from
the older correction archive's unnormalized probe squared norms. The x-axis
is the median of10,000 `JE_per_dim` values;the y-axis is the arithmetic mean
of10,000 `DreamSim_NN` values. No additional filtering or smoothing is applied.
Full precision statistics,hashes and units are in `sit-xl-cfg-summary.json`
and `sit-xl-cfg-manifest.json` in the same raw directory.

## Evaluation provenance

Official source: <https://github.com/willisma/SiT>,commit
`cbde832a40b153ccc79603412409da9c9b0c568c`. Checkpoint SHA256:
`e645b5cd82d1d645cfd9b7c96041b56b2a0aa61faed90c0869e79be02ab55aca`.
The parameter count used for marker area is675,129,632.

Generation uses20 actual Euler intervals over21 time points,t=0 noise to
t=1 data,and the official three-channel guidance implementation. Each
velocity call evaluates conditional and null branches;thus20 velocity calls
cost40 backbone image-branch evaluations. JE uses8 output Rademacher VJPs of
the complete discrete latent map,FP32,TF32/autocast off,native batch16.
DreamSim uses the frozen0.2.1 ensemble and exact FP32 nearest-neighbor search
over all1,281,167 ImageNet training images. VAE is the frozen EMA checkpoint
with.18215 scaling. The complete frozen protocol is bundled beside the raw
data;its original absolute paths are provenance,not plotting dependencies.

A NumPy-int64 JSON receipt failure was repaired with a metadata-only
serializer. The protocol and all numerical source files remained unchanged.
The five preserved initial64-image output arrays match the recovered arrays
bit for bit. `sit-xl-cfg-recovery-validation.json` records that check. Compact
original results and producer code were committed as
`2cf95a2fd0d9426db808cc6bdf08baa7d1f71bb9` in the private backup repository.
Full initial noises,probe realizations,lossless images,endpoint latents and
VJP vectors remain preserved with that experiment;the portable paper package
contains all per-noise/per-probe scalars needed to recreate this figure.

## Editing map

- Add/remove a curve or change its tag: `load()` in `size_guidance_split.py`.
- Model-family colors,point areas and darkness: `FAMILY`,`dot_area`,`ramp`.
- Direct labels and limits: `size_guidance_split_labels.py`;search
  `SiT-XL/2|cfg`. The paper layout is `("intervention","col")`.
- Panel sizes: `STACK_HEIGHT`,`STACK_RATIO`. All labels keep the shared
  paper-font roles;the bottom panel has added room for the released CFG trail.
- Measured values: `data/sit-xl-cfg.json`;rebuild from raw scalars with the
  helper above. Appearance edits must preserve measured values.
- Reveal slides: `REVEAL_A`;the XL CFG trail appears with the other SiT
  inference trails in step2 and persists through the final paper frame.

