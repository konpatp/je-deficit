"""Generate one image with a SiT-S/2 conditioning model from Figures 12, 39 and 40."""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

DEPTHS = {1: 0, 25: 4, 115: 6, 252: 7, 589: 9, 1000: 16}


def checkpoint(family, count):
    if count == 1:
        return "wordnet-depth00"
    if family in ("wordnet", "random"):
        name = "permuted" if family == "random" else family
        return f"{name}-depth{DEPTHS[count]:02d}"
    return f"{family}-k{count:04d}"


@torch.no_grad()
def endpoint(model, noise, labels):
    # The paper follows the velocity from noise at t=0 to data at t=1.
    x = noise
    dt = 1.0 / 20
    for i in range(20):
        t = x.new_full((len(x),), i * dt)
        x = x + dt * model(x, t, labels)
    return x


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["wordnet", "random", "ibot", "mae", "dinov2"])
    parser.add_argument("count", type=int, choices=DEPTHS)
    parser.add_argument("--condition", type=int, default=0, help="Group index, starting at zero")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", type=Path, help="Local EMA safetensors file")
    args = parser.parse_args()
    if not 0 <= args.condition < args.count:
        parser.error("The condition must be between zero and the number of groups minus one.")

    sys.path.insert(0, str(Path("SiT").resolve()))
    from models import SiT_models
    from diffusers import AutoencoderKL
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    name = checkpoint(args.family, args.count)
    file = args.weights or hf_hub_download("konpat/je-deficit", f"conditioning/{name}/ema.safetensors",
                                           revision="ab3327c85e0614bd61b40e724611a9d5d72cd2c3")
    model = SiT_models["SiT-S/2"](input_size=32, num_classes=1000, class_dropout_prob=0.1, learn_sigma=True)
    model.load_state_dict(load_file(str(file)), strict=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    noise = torch.randn((1, 4, 32, 32), generator=torch.Generator().manual_seed(args.seed))
    label = 1000 if args.count == 1 else args.condition
    latent = endpoint(model, noise.to(device), torch.tensor([label], device=device))
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema",
                                       revision="f04b2c4b98319346dad8c65879f680b1997b204a")
    image = vae.to(device).decode(latent / 0.18215).sample[0]
    pixels = ((image.clamp(-1, 1) + 1) * 127.5).round().byte()
    output = Path("out") / f"{name}-{label}-{args.seed}.png"
    output.parent.mkdir(exist_ok=True)
    Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy()).save(output)
    print(output)


if __name__ == "__main__":
    main()
