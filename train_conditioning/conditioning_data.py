"""ImageNet latents paired with one of the paper's label groups (new file; official SiT reads images and class folders).

Row i is always image i of the ImageNet-1k training split in ImageFolder order.
"""
import json
from glob import glob
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

NULL_LABEL = 1000  # SiT's "no label" row
WORDNET_DEPTH = {1: 0, 25: 4, 115: 6, 252: 7, 589: 9, 1000: 16}


def condition_labels(labels_dir, family, groups):
    """The label of every image. One group means no label at all, for every family."""
    labels_dir = Path(labels_dir)
    classes = np.load(labels_dir / "common/original-labels.npy")
    if groups == 1:
        return np.full_like(classes, NULL_LABEL)
    if family in ("wordnet", "random"):
        if family == "random":  # the same groups, but each image got another image's class
            classes = np.load(labels_dir / "permuted/labels.npy")
        depth = json.loads((labels_dir / f"wordnet/depth-{WORDNET_DEPTH[groups]:02d}.json").read_text())
        labels = np.asarray(depth["class_to_condition"])[classes]
    else:  # ibot, dinov2, mae: clusters of image features
        labels = np.load(labels_dir / f"{family}/labels-k{groups:04d}.npy")
    assert labels.min() >= 0 and labels.max() < groups
    return labels.astype(np.int64)


class ConditionedLatents(Dataset):
    """VAE posteriors written by cache_latents.py: [image, (original, flipped), (4 means, 4 log variances), 32, 32]."""

    def __init__(self, latents_dir, labels_dir, family, groups):
        self.files = sorted(glob(f"{latents_dir}/moments-*.npy"))
        lengths = [len(np.load(name, mmap_mode="r")) for name in self.files]
        self.starts = np.cumsum([0] + lengths)
        self.labels = condition_labels(labels_dir, family, groups)
        assert self.starts[-1] == len(self.labels), f"{self.starts[-1]} latents for {len(self.labels)} labels"
        # The paper keeps 16,000 images out of training.
        self.rows = np.setdiff1d(np.arange(len(self.labels)), np.load(Path(labels_dir) / "common/holdout.npy"))
        self.arrays = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.arrays is None:  # opened once in each worker
            self.arrays = [np.load(name, mmap_mode="r") for name in self.files]
        row = self.rows[index]
        part = np.searchsorted(self.starts, row, side="right") - 1
        flipped = int(torch.randint(2, ()))
        moments = np.array(self.arrays[part][row - self.starts[part], flipped])
        return torch.from_numpy(moments), int(self.labels[row])


def sample_latents(moments, scale=0.18215):
    """A fresh draw from the VAE posterior, as `vae.encode(x).latent_dist.sample().mul_(0.18215)` does in official SiT."""
    mean, logvar = moments.chunk(2, dim=1)
    return (mean + torch.exp(0.5 * logvar.clamp(-30, 20)) * torch.randn_like(mean)) * scale
