# The Jacobian Energy Deficit in Generative Modeling

[Project page](https://jedeficit.konpat.me) · [arXiv](https://arxiv.org/abs/2612.27729) · [Paper (PDF)](paper.pdf?raw=1) · [JE estimator](lipdiff/je.py) · [Weights](https://huggingface.co/konpat/je-deficit) · [Sample a model](CHECKPOINTS.md) · [Train a model](train_conditioning/README.md)

Turning noise into images is hard because some nearby noises must become very different images. That demands a generator that stretches its input a lot. Neural networks prefer to be smooth, so they supply less stretch than the task demands. We measure stretch with **Jacobian energy (JE)** and call the gap the **JE deficit**.

![Six examples from Figure 3: moving the noise toward low JE repairs the image, toward high JE breaks it](docs/headline.png)

*Same generator, same class, same starting noise. Moving the noise toward low JE repairs the image. Moving it toward high JE breaks it (Figure 3).*

The gap has two sides, and you can work on either:

- **Demand less stretch.** Pick a low-JE noise, use more specific class conditions, or choose an autoencoder with low path stretch.
- **Supply more stretch.** Use a larger model, longer training or stronger guidance. The generator's JE goes up, and its images improve.

So low JE is good when you compare noises for one generator, and high JE is good when you compare generators.

This repository has the JE estimator, the noise search, every figure of the paper, our model weights and the training code for our class-condition models.

## Setup

Use Python 3.11. From the repository root, run

~~~sh
python -m pip install -r requirements.txt
~~~

This is enough to redraw the figures on a CPU. To measure JE, also install PyTorch. We tested 2.7.1.

## Measure JE for your own generator

For a generator $G$ and a noise vector $z$ with Jacobian $J(z)$, and $d$ output coordinates:

$$\mathrm{JE}(z) = \frac{\lVert J(z) \rVert_F^2}{d}$$

`je` estimates this without building the Jacobian. You get one score per noise vector.

~~~python
import torch
from lipdiff.je import je

generator = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.Tanh(), torch.nn.Linear(64, 32))
noise = torch.randn(8, 16)
print(je(generator, noise).shape)  # torch.Size([8])
~~~

Replace `generator` with your own model. It must process each example independently. The estimate uses 8 random probes, and each needs one backward pass. Pass `probes=32` for a less noisy score.

## Generate the images in Figure 3

These are the images at the top of this page. Start from one noise vector. At each step, the search tries eight small changes and keeps the one with the lowest JE. A second search keeps the highest instead. The generator is iMF-XL/2 ([Improved MeanFlow](https://github.com/Lyy-iiis/imeanflow)).

On a CUDA machine with PyTorch 2.7.1, run

~~~sh
python -m pip install diffusers==0.35.1 huggingface_hub==0.36.0 safetensors==0.7.0
git clone https://github.com/Lyy-iiis/imeanflow.git
git -C imeanflow checkout 04687983e821b3ad01f54f03dc44194a33c20c54
python noise_search.py --label 207 --steps 1
~~~

This takes one step, to check that everything runs. The images will hardly change. It downloads iMF-XL/2 and the decoder. Open `out/noise-search/207-0031/1/` for the starting image, both results and their JE scores. For the paper’s 1,000 steps, omit `--steps 1`. Omit both options to run all six examples. At about 16 minutes per direction, the six pairs take roughly three hours on one GPU. Small numerical differences can change which proposal wins and alter later images.

## Reproduce the main results

Each result below has two commands. The first plots one example and saves its values as a CSV. The second rebuilds the paper figure and checks it. Both use saved measurements on a CPU and write to `out/figures/`.

### Choosing a starting point (Figure 5)

We ranked noise vectors by JE within each class and split them into ten groups. In all eight settings, the group with the lowest JE produced images closest to the training set on average, measured by DreamSim distance to the nearest training image.

![Paper figure: noise selection by JE across generator families](docs/noise_selection_arxiv.png)

The iMF-XL/2 example writes `imf-xl.pdf` and `imf-xl.csv` with distance, precision and FID for all ten groups.

~~~sh
# One example, with a CSV
python make_figures.py noise-selection-families --model imf-xl

# The paper figure, checked
python make_figures.py noise-selection-families
~~~

### Changing the generator (Figure 7)

Larger models, longer training and stronger guidance generally raise the JE the generator supplies. Its images also move closer to the training set.

![Paper figure: JE across model size, training and guidance](docs/size_guidance_by_intervention_stacked.png)

To generate images at each training stage, see [Figure 7 checkpoints](CHECKPOINTS.md).

For SiT-B/2, the plot separates longer training from extra sampling steps.

~~~sh
# One example, with a CSV
python make_figures.py size-guidance --model sit-b

# The paper figure, checked
python make_figures.py size-guidance
~~~

### Four ways to rank 100,000 noise vectors (Figure 6b)

For each measure, the dots show how far the lowest and highest fifths lie from the nearest training image. On guided SiT-B/2, JE, image likelihood and inversion stability separate the groups about equally well. Weight sensitivity barely separates them.

![Paper figure: noise heuristics compared on guided generation](docs/cfg2_range_100k.png)

Use `je`, `weight`, `likelihood` or `stability` to plot the five groups for one measure.

~~~sh
# One example, with a CSV
python make_figures.py noise-heuristics-guided-100k --score je

# The paper figure, checked
python make_figures.py noise-heuristics-guided-100k
~~~

### Choosing an autoencoder before training (Figure 10)

Choose the autoencoder with low path stretch. Path stretch measures how much the decoded image changes on the way between neighboring latents, so you can compute it before you train any generator. We held out each of 20 autoencoders in turn and predicted its SiT-XL FID. The predicted and observed rankings had a Spearman correlation of 0.79 using path stretch. The published iFID score, which rates decoded midpoints between neighboring latents, reached 0.76.

![Paper figure: path stretch against FID for 20 autoencoders](docs/path_stretch_single_leaderboard20.png)

Choose `sit-b` or `sit-xl`. Each CSV includes all 20 autoencoders and their held-out predictions.

~~~sh
# One example, with a CSV
python make_figures.py path-stretch-fid --model sit-b

# The paper figure, checked
python make_figures.py path-stretch-fid
~~~

### More specific class conditions (Figure 12)

We trained SiT-S/2 with more and more specific labels, from no labels to 1,000 groups. The groups come from WordNet classes, from shuffled classes or from clusters of image features. With WordNet labels, FID fell from 96.3 to 66.3 as we went from no labels to 1,000 classes. Shuffling the labels erased the improvement (FID 96.6). The figure shows JE beside FID.

![Paper figure: endpoint JE across conditioning representations](docs/conditioning_endpoint_je_ibot_median.png)

Choose `wordnet`, `random` or `ibot` to see how JE and FID change as you add labels.

~~~sh
# One example, with a CSV
python make_figures.py conditioning-endpoint --labels wordnet

# The paper figure, checked
python make_figures.py conditioning-endpoint
~~~

You can [sample from these models](CHECKPOINTS.md#conditioning-in-figures-12-36-and-37) or [train them yourself](#train-the-class-condition-models).

## Find any figure

List all 43 figure commands and the choices available for each, including the appendix.

~~~sh
python make_figures.py --list
~~~

## Check the numbers and figures

Compare 301 values from the paper with the values computed from saved data.

~~~sh
python reproduce.py
~~~

Rebuild every figure and compare it with the paper.

~~~sh
python make_figures.py
~~~

[COVERAGE.md](COVERAGE.md) lists the checks, setup details and remaining gaps.

## Model weights

The SiT-S/2, B/2, L/2 and XL/2 models in our SiT measurements are the public [FID Lottery checkpoints](https://huggingface.co/nicolas-dufour/fid-lottery/tree/2803ed34a946d7aa64e0d029262e09b00c058164) of Dufour, Efros and Pérez ([arXiv:2606.20536](https://arxiv.org/abs/2606.20536); MIT license). We pin revision `2803ed34`. [data/fid-lottery-weights.json](data/fid-lottery-weights.json) records each file's size and SHA-256, and [CHECKPOINTS.md](CHECKPOINTS.md#fid-lottery-sit-models) maps each run name in our data to its file.

Our own weights are at [konpat/je-deficit](https://huggingface.co/konpat/je-deficit): the iMF and GAT snapshots, and the 26 SiT-S/2 models we trained with different class conditions. [The code that trains those 26](#train-the-class-condition-models) is in this repository.

## Train the class-condition models

[train_conditioning](train_conditioning/README.md) trains any of the 26 SiT-S/2 models in Figures 12, 36 and 37. It is official SiT with one patch and two new files. The label groups download from our weights page. You need ImageNet, 84 GB for its latents, and one GPU. One model takes about 12 hours on an A100.

After the [setup](train_conditioning/README.md#run-it), run this in the `SiT` folder:

~~~sh
torchrun --nproc_per_node=1 train.py --latents-dir latents --labels-dir je-deficit/conditioning/labels --family wordnet --groups 1000
~~~

We retrained three of the 26 models from scratch. Each FID is about 1 point higher than in the paper, and the finding holds: real classes lower FID, shuffled classes do not. [See the scores and what differs](train_conditioning/README.md#how-close-it-gets-to-the-paper).

## Citation

```bibtex
@misc{preechakul2026jacobian,
  title = {The Jacobian Energy Deficit in Generative Modeling},
  author = {Konpat Preechakul and Jorge Diaz Chao and Donghoon Ahn and Runqian Wang
            and A. Sophia Koepke and Nicolas Dufour and Alexei A. Efros},
  year = {2026},
  eprint = {2612.27729},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV}
}
```

[MIT license](LICENSE)
