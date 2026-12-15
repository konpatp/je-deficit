"""Sample two-dimensional flows for the tree-shaped distribution (Fig. 6a) or the 18 other distributions (Fig. 28)."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.modulation = nn.Linear(width, 3 * width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)

    def forward(self, x, condition):
        shift, scale, gate = self.modulation(condition).chunk(3, dim=-1)
        update = self.norm(x) * (1 + scale) + shift
        return x + gate * self.fc2(F.silu(self.fc1(update)))


class Velocity(nn.Module):
    def __init__(self, width, blocks, embedding_scale, tree):
        super().__init__()
        self.tree = tree
        self.input = nn.Linear(2, width)
        frequencies = embedding_scale * torch.exp(-math.log(10000) * torch.arange(64) / 64)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.time = nn.Sequential(nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(Block(width) for _ in range(blocks))
        self.output = nn.Linear(width, 2)

    def forward(self, x, t):
        angles = t[:, None] * self.frequencies
        condition = F.silu(self.time(torch.cat([angles.cos(), angles.sin()], dim=1)))
        hidden = self.input(x)
        for block in self.blocks:
            hidden = block(hidden, condition)
        v = self.output(hidden)
        if self.tree:
            return v
        # The representation models learn a correction to the Gaussian velocity.
        return v + x * ((2 * t - 1) / ((1 - t).square() + t.square()))[:, None]


def decode(z, rep):
    x, y = (z.double() * rep["scale"] + z.new_tensor(rep["center"], dtype=torch.double)).unbind(-1)
    a = rep.get("amount", 0)
    kind = rep["kind"]
    if kind == "bend":
        y = y - a * x.square()
    elif kind == "sine":
        y = y - a * torch.sin(2 * x)
    elif kind == "sinh":
        x, y = x.asinh() / a, y.asinh() / a
    elif kind == "anisotropic":
        x, y = x / a, y * a
    elif kind == "twist":
        angle = -a * ((1 + (x.square() + y.square())).sqrt() - 1)
        c, s = angle.cos(), angle.sin()
        x, y = c * x - s * y, s * x + c * y
    elif kind != "identity":
        raise ValueError(kind)
    return torch.stack([x, y], dim=-1)


@torch.no_grad()
def sample(model, x, steps):
    if model.tree:
        sigma = (80**(1/7) + torch.linspace(0, 1, steps - 1) * (0.002**(1/7) - 80**(1/7)))**7
        grid = [1., *(sigma / (1 + sigma)).tolist(), 0.]
    else:
        grid = [1 - i / steps for i in range(steps + 1)]
    for t, s in zip(grid, grid[1:]):
        dt = s - t if model.tree else -1 / steps
        time = x.new_full((len(x),), t)
        v = model(x, time)
        proposal = x + dt * v
        if model.tree and s == 0:
            return proposal
        next_time = time.new_full(time.shape, s) if model.tree else time + dt
        x = x + (0.5 * dt) * (v + model(proposal, next_time))
    return x


def main():
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="tree or a target such as spiral")
    parser.add_argument("--arch", default="w32x2", choices=["w32x2", "w64x3"])
    parser.add_argument("--representation", default="identity")
    parser.add_argument("--seed", type=int, help="Training seed")
    args = parser.parse_args()
    tree = args.target == "tree"
    seed = args.seed if args.seed is not None else (0 if tree else 11)
    key = "tree" if tree else f"{args.target}/{args.arch}"
    def fetch(name):
        return hf_hub_download("konpat/je-deficit", "toy/" + name,
                               revision="afa1d2552aa0cf86b21a35894ef4e3323473a14f")

    index = json.loads(Path(fetch("manifest.json")).read_text())
    if key not in index:
        parser.error("Unknown target. See toy/manifest.json for choices.")
    cfg = index[key]
    member = f"{args.representation}.{seed}"
    if member not in cfg["members"]:
        parser.error("Choose one of " + ", ".join(cfg["members"]))
    weights = load_file(fetch(key + "/ema.safetensors"))
    model = Velocity(**cfg["architecture"])
    model.load_state_dict({k: v[cfg["members"].index(member)] for k, v in weights.items()})
    noise = torch.randn((1024, 2), generator=torch.Generator().manual_seed(42))
    points = sample(model, noise, cfg["steps"])
    if not tree:
        points = decode(points, cfg["representations"][args.representation])
    path = Path("out") / key / f"{member}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np
    np.savetxt(path, points.numpy(), delimiter=",", header="x,y", comments="")
    print(path)


if __name__ == "__main__":
    main()
