# Model checkpoints

## Figure 7 training snapshots

[Download the weights](https://huggingface.co/konpat/je-deficit) or run a command below to fetch one EMA checkpoint and its decoder. To redraw Figure 7 from saved data, run `python make_figures.py size-guidance` on CPU.

| Model | Steps | Files |
| --- | --- | --- |
| GAT-S/2 | 10000, 20000, 30000, 40000, 50000 | [GAT-S](https://huggingface.co/konpat/je-deficit/tree/main/gat-s) |
| GAT-B/2 | 10000, 20000, 30000, 40000, 50000 | [GAT-B](https://huggingface.co/konpat/je-deficit/tree/main/gat-b) |
| iMF-B/2 | 100000, 200160, 300240, 400320 | [iMF-B](https://huggingface.co/konpat/je-deficit/tree/main/imf-b) |

### Generate an image

Use Python 3.11 with PyTorch 2.7.1 and torchvision 0.22.1. From the repository root, install the additional dependencies.

~~~sh
python -m pip install Pillow timm==1.0.22 einops diffusers==0.35.1 huggingface_hub==0.36.0 safetensors==0.7.0
~~~

For GAT, run

~~~sh
git clone https://github.com/hse1032/GAT.git
git -C GAT checkout 3274a6d2a82b9ce5745a2504a388cf60581279fa
python sample_checkpoint.py gat-s 10000 --label 207
python sample_checkpoint.py gat-b 50000 --label 207
~~~

For iMF, use the same checkout as the [Figure 3 search](README.md#generate-the-images-in-figure-3). If you already have it, skip the first two commands.

~~~sh
git clone https://github.com/Lyy-iiis/imeanflow.git
git -C imeanflow checkout 04687983e821b3ad01f54f03dc44194a33c20c54
python sample_checkpoint.py imf-b 100000 --label 207
~~~

Each command saves a 256 × 256 PNG in `out/`. Change the step to compare training stages at the same seed. Use `--seed` for a new noise or `--label` for an ImageNet class from 0 to 999. To use a downloaded file, add `--weights path/to/ema.safetensors`.

The [manifest](https://huggingface.co/konpat/je-deficit/blob/d462aca926d7723a5627f09fcc8a74341f486e59/release_manifest.json) records the source and export hashes. The study uses EMA throughout. Raw generator weights are available for all four iMF checkpoints and for both GAT sizes at 20000, 40000 and 50000 steps.

## Two-dimensional flows in Figures 6a and 28

Install PyTorch, NumPy, safetensors and huggingface_hub. Each command downloads one set of EMA weights and saves 1,024 points in a CSV under `out/`.

~~~sh
python sample_toy.py tree --seed 0
python sample_toy.py spiral --arch w64x3 --representation radial-twist --seed 23
~~~

For the tree-shaped distribution, choose a training seed from 0 to 4. For the other 18 distributions, choose `w32x2` or `w64x3`, a training seed of 11, 23 or 37, and one of seven representations. The [manifest](https://huggingface.co/konpat/je-deficit/blob/afa1d2552aa0cf86b21a35894ef4e3323473a14f/toy/manifest.json) lists every target, representation and solver schedule. The samples use fresh Gaussian noise. To redraw the measured figures, use `python make_figures.py noise-toy` or `python make_figures.py toy-stretch-summary`.

## Conditioning in Figures 12, 36 and 37

The 26 SiT-S/2 checkpoints share one unconditional model. For each of five label families, you can choose 25, 115, 252, 589 or 1,000 groups. Use the same seed to see how the images change. Group IDs are specific to each family and group count.

After the [dependency setup](#generate-an-image), run

~~~sh
git clone https://github.com/willisma/SiT.git
git -C SiT checkout cbde832a40b153ccc79603412409da9c9b0c568c
python sample_conditioning.py wordnet 1
python sample_conditioning.py wordnet 25 --condition 3
python sample_conditioning.py ibot 25 --condition 3
~~~

Choose `wordnet`, `random`, `ibot`, `dinov2` or `mae`. Count 1 selects the unconditional model. The script runs the paper’s 20 Euler steps and saves a PNG in `out/`. The [label maps](https://huggingface.co/konpat/je-deficit/tree/main/conditioning/labels) give the assignments used for training. To plot the measured results, run `python make_figures.py conditioning-endpoint --labels wordnet`. To train these models yourself, see the [training code](train_conditioning/README.md).

## Other weights

- The Figure 3 search downloads [iMF-XL/2](https://huggingface.co/Lyy0725/iMF) automatically.
- The Figure 7 correction sweep uses the [original SiT-XL/2 correction checkpoint](https://huggingface.co/sunovivid/correction-training-sit/blob/dcede8da62c47f04ec5226a084c083f16d9263ee/original/model.safetensors). Its SHA-256 begins with `8a290d50`.
- The [FID Lottery comparison](COVERAGE.md#weight-sensitivity-in-the-guided-sit-plot) uses separate SiT checkpoints. The repository includes saved measurements for those figures, and [FID Lottery SiT models](#fid-lottery-sit-models) below links each checkpoint.
- Appendix E includes the supplied examples and digitized curves. We have no verified checkpoint IDs for those runs.

## FID Lottery SiT models

The SiT runs in `figure_sources/data/` use the public [FID Lottery checkpoints](https://huggingface.co/nicolas-dufour/fid-lottery/tree/2803ed34a946d7aa64e0d029262e09b00c058164) (Dufour, Efros and Pérez, [arXiv:2606.20536](https://arxiv.org/abs/2606.20536)), pinned to revision `2803ed34`. A run name gives the model and the training step. Every run without a seed uses seed 3279, the only seed published after 400,000 steps.

| Run name in our data | File in the repository |
| --- | --- |
| `lottery-sit-s2-500k-…` | `sit_s_2/step_500000/seed_3279.safetensors` |
| `lottery-sit-s2-1p5m-…` | `sit_s_2/step_1500000/seed_3279.safetensors` |
| `lottery-sit-s2-2m-…` | `sit_s_2/step_2000000/seed_3279.safetensors` |
| `lottery-sit-b2-500k-…` | `sit_b_2/step_500000/seed_3279.safetensors` |
| `lottery-sit-b2-1m-…` | `sit_b_2/step_1000000/seed_3279.safetensors` |
| `lottery-sit-b2-1p5m-…` | `sit_b_2/step_1500000/seed_3279.safetensors` |
| `lottery-sit-b2-2m-…`, "FID Lottery SiT-B/2 EMA2M seed3279" | `sit_b_2/step_2000000/seed_3279.safetensors` |
| `lottery-sit-xl2-2m-…` | `sit_xl_2/step_2000000/seed_3279.safetensors` |
| Weight sensitivity: the 25 SiT-B/2 seeds in [coverage](COVERAGE.md#weight-sensitivity-in-the-guided-sit-plot) | `sit_b_2/step_400000/seed_<seed>.safetensors` |

[data/fid-lottery-weights.json](data/fid-lottery-weights.json) lists the size and SHA-256 of every file. `tests/test_fid_lottery_weights.py` checks that every run name in our data resolves to a listed file. To fetch one checkpoint at the pinned revision, run

~~~sh
python -m pip install huggingface_hub==0.36.0
python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('nicolas-dufour/fid-lottery', 'sit_b_2/step_2000000/seed_3279.safetensors', revision='2803ed34a946d7aa64e0d029262e09b00c058164'))"
~~~

Then compare `sha256sum` of the downloaded file with its entry in the JSON file.

