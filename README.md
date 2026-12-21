# The Jacobian Energy Deficit in Generative Modeling

[Project page](https://jedeficit.konpat.me) · [Paper (PDF)](paper.pdf?raw=1) · [JE estimator](lipdiff/je.py) · [Weights](https://huggingface.co/konpat/je-deficit) · [Sample a model](CHECKPOINTS.md)

Jacobian energy (JE) measures how much a generator stretches small changes in its input. We call the gap between the JE the task demands and the JE the network supplies the **JE deficit**.

## Model weights

The SiT-S/2, B/2, L/2 and XL/2 models in our SiT measurements are the public [FID Lottery checkpoints](https://huggingface.co/nicolas-dufour/fid-lottery/tree/2803ed34a946d7aa64e0d029262e09b00c058164) of Dufour, Efros and Pérez ([arXiv:2606.20536](https://arxiv.org/abs/2606.20536); MIT license). We pin revision `2803ed34`. [data/fid-lottery-weights.json](data/fid-lottery-weights.json) records each file's size and SHA-256, and [CHECKPOINTS.md](CHECKPOINTS.md#fid-lottery-sit-models) maps each run name in our data to its file. Our own iMF and GAT snapshots are at [konpat/je-deficit](https://huggingface.co/konpat/je-deficit).

## Setup

Use Python 3.11. From the repository root, run

~~~sh
python -m pip install -r requirements.txt
~~~

## Measure JE for your own generator

Install PyTorch to use the estimator. Pass a batch of noise vectors to a PyTorch generator that processes each example independently. You get one JE score per vector.

~~~python
from lipdiff.je import je
scores = je(generator, noise)
~~~

## Generate the images in Figure 3

Start from one noise vector. At each step, the search tries eight small changes and keeps the one with the lowest JE. A second search takes the highest instead. Both use the same generator and class.

![Six examples of noise optimization from Figure 3](docs/headline.png)

On a CUDA machine with PyTorch 2.7.1, run

~~~sh
python -m pip install diffusers==0.35.1 huggingface_hub==0.36.0 safetensors==0.7.0
git clone https://github.com/Lyy-iiis/imeanflow.git
git -C imeanflow checkout 04687983e821b3ad01f54f03dc44194a33c20c54
python noise_search.py --label 207 --steps 1
~~~

This downloads iMF-XL/2 and the decoder. Open `out/noise-search/207-0031/1/` for the starting image, both results and their JE scores. For the paper’s 1,000 steps, omit `--steps 1`. Omit both options to run all six examples. At about 16 minutes per direction, the six pairs take roughly three hours on one GPU. Small numerical differences can change which proposal wins and alter later images.

## Reproduce the main results

The first command plots one example and saves its values as a CSV. The second rebuilds the paper figure and checks it. Both use saved measurements on CPU. Look in `out/figures/` under the figure name.

### Choosing a starting point

We ranked noise vectors by JE within each class and split them into ten groups. In all eight settings, the group with the lowest JE produced images closest to the training set on average.

![Paper figure: noise selection by JE across generator families](docs/noise_selection_arxiv.png)

The iMF-XL/2 example writes `imf-xl.pdf` and `imf-xl.csv` with distance, precision and FID for all ten groups.

~~~sh
python make_figures.py noise-selection-families --model imf-xl
~~~

~~~sh
python make_figures.py noise-selection-families
~~~

### Four ways to rank 100,000 noise vectors

For each measure, the dots show how far the lowest and highest fifths lie from the nearest training image. On guided SiT-B/2, likelihood and inversion stability separate the groups more than JE does. Weight sensitivity barely separates them.

![Paper figure: noise heuristics compared on guided generation](docs/cfg2_range_100k.png)

Use `je`, `weight`, `likelihood` or `stability` to plot the five groups for one measure.

~~~sh
python make_figures.py noise-heuristics-guided-100k --score je
~~~

~~~sh
python make_figures.py noise-heuristics-guided-100k
~~~

### Changing the generator

Larger models, longer training and stronger guidance generally increase the JE the generator supplies. The generated images also move closer to the training set.

![Paper figure: JE across model size, training and guidance](docs/size_guidance_by_intervention_stacked.png)

To generate images at each training stage, see [Figure 7 checkpoints](CHECKPOINTS.md).

For SiT-B/2, the plot separates longer training from extra sampling steps.

~~~sh
python make_figures.py size-guidance --model sit-b
~~~

~~~sh
python make_figures.py size-guidance
~~~

### Choosing an autoencoder before training

Path stretch measures how much the decoded image changes between neighboring latents. We held out each of 20 autoencoders in turn and predicted its SiT-XL FID. The predicted and observed rankings had a Spearman correlation of 0.79 using path stretch and 0.76 using iFID.

![Paper figure: path stretch against FID for 20 autoencoders](docs/path_stretch_single_leaderboard20.png)

Choose `sit-b` or `sit-xl`. Each CSV includes all 20 autoencoders and their held-out predictions.

~~~sh
python make_figures.py path-stretch-fid --model sit-b
~~~

~~~sh
python make_figures.py path-stretch-fid
~~~

### More specific class conditions

We used each image’s class label as the condition for SiT-S/2. With WordNet labels, FID fell from 96.3 to 66.3 as we went from no labels to 1,000 classes. Shuffling the labels erased the improvement (FID 96.6).

![Paper figure: endpoint JE across conditioning representations](docs/conditioning_endpoint_je_ibot_median.png)

Choose `wordnet`, `random` or `ibot` to see how JE and FID change as you add labels.

~~~sh
python make_figures.py conditioning-endpoint --labels wordnet
~~~

~~~sh
python make_figures.py conditioning-endpoint
~~~

The [FID Lottery checkpoints](CHECKPOINTS.md#fid-lottery-sit-models) are public. You can also redraw the figures from the saved measurements.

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

Rebuild and compare all registered figures.

~~~sh
python make_figures.py
~~~

[COVERAGE.md](COVERAGE.md) lists the checks, setup details and remaining gaps.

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
