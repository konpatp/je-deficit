# Training the SiT-S/2 conditioning models

This code trains the 26 SiT-S/2 models of the conditioning study (Figures 12, 36 and 37). It is official SiT with one patch and two new files.

## How close it gets to the paper

We trained 4 of the 26 models from scratch with this code and scored each with the paper's FID-50K code. All four scores are about 1 point worse than the paper's. The pattern is the same: real classes and image clusters lower FID, and shuffled classes do not.

| Training labels | Paper's FID-50K | This code |
|---|---|---|
| 1,000 classes | 66.34 | 67.38 |
| 25 clusters of iBOT features | 84.47 | 85.58 |
| None | 96.28 | 97.29 |
| 1,000 classes, shuffled between images | 96.59 | 97.39 |

- Each row is one training run, so we do not know how much the score varies between runs.
- We do not know what causes the 1-point gap. One known difference is the order of the images. Like official SiT, this code shows every image once per epoch. The paper's runs drew each batch at random with repeats. Our four runs were interrupted and resumed several times, and each resume starts a new epoch.
- The four runs used the paper's cached latents. We checked `cache_latents.py` against them on 16 images, not on all of ImageNet.
- We have not trained the other 22 models with this code. Only one of our four runs uses image clusters.

## What we changed

| File | Change |
|---|---|
| `sit.patch` | Edits to official `train.py`. The model, the loss and the EMA are untouched. |
| `conditioning_data.py` | New. Pairs each image with one of the paper's label groups. |
| `cache_latents.py` | New. Encodes ImageNet once, so training does not run the VAE. |

In `train.py`:
- labels come from our groups instead of the class folders;
- 16,000 images are held out;
- the learning rate warms up over 1,000 steps;
- activations use bfloat16; weights, gradients and optimizer states stay in float32;
- a checkpoint can be resumed;
- the script no longer samples images during training.

## Run it

Use Python 3.11 with PyTorch 2.6 or later, `timm`, `diffusers`, `torchdiffeq` and `huggingface_hub`. Start in the root of this repository.

```sh
git clone https://github.com/willisma/SiT.git
git -C SiT checkout cbde832a40b153ccc79603412409da9c9b0c568c
git -C SiT apply ../train_conditioning/sit.patch
cp train_conditioning/conditioning_data.py train_conditioning/cache_latents.py SiT/
cd SiT

hf download konpat/je-deficit --include "conditioning/labels/*" --local-dir je-deficit
torchrun --nproc_per_node=1 cache_latents.py --data-path /path/to/imagenet/train --latents-dir latents
torchrun --nproc_per_node=1 train.py --latents-dir latents --labels-dir je-deficit/conditioning/labels \
    --family wordnet --groups 1000
```

The latents take 84 GB. Keep them on a local disk or in memory: training reads about 2,400 images a second. We tested this code on one GPU only. One model takes about 12 hours on an A100.

| Models | Command |
|---|---|
| No labels | `--family wordnet --groups 1` (one model, shared by all five families) |
| WordNet groups | `--family wordnet --groups 25`, `115`, `252`, `589` or `1000` |
| Shuffled labels | `--family random`, same group counts |
| Image clusters | `--family ibot`, `dinov2` or `mae`, same group counts |

The defaults are the paper's settings: 400,000 steps, batch size 256, AdamW at 1e-4 without weight decay, EMA 0.9999 and 10% label dropout. Checkpoints go to `results/FAMILY-GROUPS/checkpoints/`, with the group count in four digits, such as `ibot-0025`; the paper uses the `ema` weights.

## Sample from your model

Go back to the root of this repository. Export the `ema` weights, then pass them to the [sampling script](../CHECKPOINTS.md#conditioning-in-figures-12-36-and-37). It also needs `safetensors`.

```sh
python -c "
import torch
from safetensors.torch import save_file
ema = torch.load('SiT/results/wordnet-1000/checkpoints/0400000.pt', map_location='cpu', weights_only=False)['ema']
save_file({name: value.contiguous() for name, value in ema.items()}, 'ema.safetensors')"
python sample_conditioning.py wordnet 1000 --condition 3 --weights ema.safetensors
```

Official SiT is under the MIT license, Copyright (c) Meta Platforms, Inc. and affiliates.
