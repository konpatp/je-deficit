# Figure 7 checkpoints

[Download the weights](https://huggingface.co/konpat/je-deficit) or run a command below to fetch one EMA checkpoint and its decoder. To redraw Figure 7 from saved data, run `python make_figures.py size-guidance` on CPU.

| Model | Steps | Files |
| --- | --- | --- |
| GAT-S/2 | 10000, 20000, 30000, 40000, 50000 | [GAT-S](https://huggingface.co/konpat/je-deficit/tree/main/gat-s) |
| GAT-B/2 | 10000, 20000, 30000, 40000, 50000 | [GAT-B](https://huggingface.co/konpat/je-deficit/tree/main/gat-b) |
| iMF-B/2 | 100000, 200160, 300240, 400320 | [iMF-B](https://huggingface.co/konpat/je-deficit/tree/main/imf-b) |

## Generate an image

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
