# Path stretch on pixels (App. D.3, D.4, Fig. 40)

Measures Eq. (app-path-stretch-discrete) on raw ImageNet training images for every conditioning
hierarchy. Two 4-GPU runs produced the released numbers; `reproduce.py` and
`make_figures.py` redraw from their saved outputs and do not need a GPU.

| Path | What it is |
|---|---|
| `frozen/source/` | The original WordNet protocol, byte-identical to the run that measured it (hashes in `frozen/source-manifest.json`, also checked by the code at run time). |
| `frozen/*.json, *.csv` | That run's protocol, normalization and scores (WordNet and permuted rows). |
| `replay_wordnet.py` | Re-measures the 25-condition WordNet point with the frozen protocol and asserts it matches within 0.1%. |
| `score_frozen.py` | Applies the same protocol, pairs and pixel cache to the MAE, iBOT-L and DINOv2-L clusterings. |
| `compare.py` | Correlates stretch with generator JE and FID per hierarchy. |
| `retained/` | The learned-hierarchy output (`learned-summary.json`) and the job specs that produced both runs. |

Rerunning needs the retained run directory (frozen source, pixel cache, pairs) and the learned-label
cohort; pass them as `--run` and `--labels`:

    python replay_wordnet.py --run RUN --out OUT
    python score_frozen.py --run RUN --labels LABELS --out OUT --workers 4

The frozen source still names the original cluster paths for ImageNet and the WordNet cohort; it is
kept byte-identical because the protocol checks its own hashes.
`tests/test_path_stretch_records.py` checks that every row of `data/conditioning-path-stretch-on-pixels.json`
equals a retained measurement.
