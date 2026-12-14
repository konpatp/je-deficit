# Model size, training and guidance

Run `python make_figures.py size-guidance` from the repository root.

The SiT-XL correction sweep and released SiT-XL guidance sweep each have five settings, 10,000 paired noises per setting and eight Rademacher probes per noise. The checkpoint and noise bank differ between sweeps. The correction archive contains squared norms. The released CFG archive already divides each norm by 4,096.

To recompute both sweeps and optionally export their per-noise tables, run the following from the root.

```sh
mkdir -p out
python figure_sources/size_guidance_data.py --output-data out/correction.json --csv out/correction.csv.gz
python figure_sources/size_guidance_xl_cfg_data.py --output-data out/cfg.json --csv out/cfg.csv.gz
```

The two manifests under `raw/size-guidance/` give input hashes and the hashes of the optional CSVs. The correction script carries over the other model families from the paper’s baseline points. The plotting code uses `data/k10-measurements.json` for their 10,000-noise estimates and reads the SiT checkpoint summaries from `data/sit-training.json` and `data/sit-jorge.json`. These summaries are separate from the two sweeps.
