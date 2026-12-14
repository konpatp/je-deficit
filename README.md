# The Jacobian Energy Deficit in Generative Modeling

[Paper (PDF)](paper.pdf?raw=1) · [JE estimator](lipdiff/je.py)

Measure how much a generator stretches its input noise. Reproduce the main results below on CPU from saved measurements.

## Setup

From the repository root, install the Python 3.11 dependencies.

~~~sh
python -m pip install -r requirements.txt
~~~

## Measure JE of your own model

With PyTorch installed, pass a batch of noise samples to a generator that processes each sample independently. You get one Jacobian energy (JE) value per sample. Lower JE means less stretch.

~~~python
from lipdiff.je import je
scores = je(generator, noise)
~~~

## Reproduce the paper

Each full figure command redraws the figure from saved measurements, saves a PDF in `out/figures/` and checks it against the paper.

### Which noises produce more typical images?

Within each class, we sort the starting noises by JE and split them into ten equal groups. Read the top row from left to right. In all four families, the lowest-JE group produces images closest to the training set.

![Paper figure: noise selection by JE across generator families](docs/noise_selection_arxiv.png)

To see just iMF-XL/2, run

~~~sh
python make_figures.py noise-selection-families --model imf-xl
~~~

Open `out/figures/noise-selection-families/imf-xl.pdf` for the plot. The accompanying `imf-xl.csv` gives distance to the nearest training image, precision and FID for each group.

Replace `imf-xl` with `imf-b`, `sit-b-25`, `sit-b-50`, `biggan`, `gat-xl`, `drifting-b` or `drifting-l`. The SiT suffix gives the number of sampling steps.

For the full comparison, run

~~~sh
python make_figures.py noise-selection-families
~~~

### How does JE compare with other ways to select noise?

We rank the same 100,000 noises four ways. Each pair of dots shows how close the bottom and top 20% come to the nearest training image. A wider gap means the score separates typical from atypical images more clearly.

![Paper figure: noise heuristics compared on guided generation](docs/cfg2_range_100k.png)

~~~sh
python make_figures.py noise-heuristics-guided-100k
~~~

### What changes when we improve a generator?

Each point represents a generator setting. Larger models, longer training and stronger guidance generally move the points to the right, toward higher JE.

![Paper figure: JE across model size, training and guidance](docs/size_guidance_by_intervention_stacked.png)

~~~sh
python make_figures.py size-guidance
~~~

### Can we predict which latent spaces are easier to generate in?

Each point represents one autoencoder. Lower path stretch tends to go with lower FID.

![Paper figure: path stretch against FID for 20 generators](docs/path_stretch_single_leaderboard20.png)

~~~sh
python make_figures.py path-stretch-fid
~~~

### What happens when labels get more specific?

We train the same model with increasingly specific class labels. JE and FID fall together for meaningful labels. Shuffling the labels largely removes the effect.

![Paper figure: endpoint JE across conditioning representations](docs/conditioning_endpoint_je_ibot_median.png)

~~~sh
python make_figures.py conditioning-endpoint
~~~

## Run all checks

Compare the numbers printed in the paper with the values computed from the saved data. The terminal shows each pair and reports any mismatch.

~~~sh
python reproduce.py
~~~

Rebuild all registered figures in one run.

~~~sh
python make_figures.py
~~~

[COVERAGE.md](COVERAGE.md) lists the checks, setup details and remaining gaps.

Konpat Preechakul · [MIT license](LICENSE)
