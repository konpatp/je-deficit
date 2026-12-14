"""Generate the low- and high-JE images in Figure 3 with guided iMF-XL/2."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel


def start(label, row):
    if not 0 <= row < 100:
        raise ValueError("Figure 3 uses noise rows 0 through 99.")
    seed = (100 * label + row) ^ 42
    return torch.randn((1, 4, 32, 32), generator=torch.Generator().manual_seed(seed))


def draws(label, row, step, device, *, report=False):
    # The paper drew 100 noises per class in two blocks of four proposals.
    # Preserve the block shapes and keys so one row can be regenerated alone.
    def rng(name, *extra):
        key = json.dumps(["e42", name, label, step, *extra], separators=(",", ":"))
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % 2**63
        return torch.Generator(device=device).manual_seed(seed)

    def signs(shape, name):
        bits = torch.randint(0, 2, shape, dtype=torch.int8, device=device,
                             generator=rng(name, shape[0]))
        return bits.float().mul_(2).sub_(1)

    if report:
        return signs((16, 100, 4096), "reported")[:, row:row + 1]

    noises, probes = [], []
    for suffix in ("", "-extra-proposals"):
        noise = torch.randn((100, 4, 4, 32, 32), device=device, generator=rng("pcn" + suffix))
        noises.append(noise[row])
        probes.append(signs((8, 100, 4, 4096), "selection" + suffix)[:, row])
    return torch.cat(noises), torch.cat(probes, dim=1)


def energy(generate, z, probes):
    # Preserve the original float32 accumulation and probe order for close ties.
    z = z.detach().requires_grad_()
    latent = generate(z)
    flat = latent.flatten(1)
    total = z.new_zeros(len(z))
    for i, v in enumerate(probes):
        grad, = torch.autograd.grad(flat, z, v, retain_graph=i + 1 < len(probes))
        total += grad.flatten(1).square().sum(1)
    return total / (len(probes) * flat.shape[1]), latent.detach()


def search(generate, label, row, direction, steps, device):
    z = start(label, row).to(device)
    choose = {"low": torch.argmin, "high": torch.argmax}[direction]
    for step in range(1, steps + 1):
        eps, probes = draws(label, row, step, device)
        proposals = math.sqrt(1 - 0.025**2) * z + 0.025 * eps
        scores, _ = energy(generate, proposals, probes)
        z = proposals.index_select(0, choose(scores).reshape(1))
    return z


def rotary(x, freqs_cis):
    # The upstream rotary operation detaches its output. JE needs its derivative.
    pairs = x.float().reshape(*x.shape[:-1], -1, 2).contiguous()
    rotated = torch.view_as_complex(pairs) * freqs_cis.to(x.device)[None, :, None]
    return torch.view_as_real(rotated).reshape_as(x).to(x.dtype)


def endpoint(model, label, z):
    t = z.new_ones(len(z))
    labels = torch.full((len(z),), label, device=z.device, dtype=torch.int32)
    velocity = model.net(z, t, t, 8 * t, 0.42 * t, 0.62 * t, labels)[0]
    return z - velocity


@torch.no_grad()
def decode(vae, latent):
    mean = latent.new_tensor([0.86488, -0.27787343, 0.21616915, 0.3738409])
    std = latent.new_tensor([4.85503674, 5.31922414, 3.93725398, 3.9870003])
    image = vae.decode(latent * std[:, None, None] + mean[:, None, None]).sample
    pixels = ((image[0] + 1) * 127.5).clamp(0, 255).round().byte()
    return Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())


def main():
    picks = json.loads(Path(__file__).with_name("figures").joinpath("headline/picks.json").read_text())
    rows = {r["cls"]: r["noise"] for r in picks["rows"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", type=int, choices=rows, help="Default runs all six classes")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--imf", type=Path, default=Path("imeanflow"))
    parser.add_argument("--output", type=Path, default=Path("out/noise-search"))
    args = parser.parse_args()
    if not 1 <= args.steps <= 1000:
        parser.error("Choose between 1 and 1000 steps.")

    sys.path.insert(0, str(args.imf.resolve()))
    from imf import iMeanFlow
    from models import imfDiT
    from huggingface_hub import hf_hub_download
    from diffusers import AutoencoderKL

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    imfDiT.apply_rotary_pos_emb = rotary
    path = hf_hub_download("Lyy0725/iMF", "iMF-XL-2.pth",
                           revision="fbc11eb6687c5b6cff9beec1e6bb28fd2be46adb")
    model = iMeanFlow("imfDiT_XL_2")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False).cuda()
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse",
                                       revision="31f26fdeee1355a5c34592e401dd41e45d25a493").cuda().eval()

    for label in ([args.label] if args.label else rows):
        row = rows[label]
        folder = args.output / f"{label}-{row:04d}" / str(args.steps)
        folder.mkdir(parents=True, exist_ok=True)
        scores = {}
        def generate(z):
            with sdpa_kernel(SDPBackend.MATH):
                return endpoint(model, label, z)

        for name in ("start", "low", "high"):
            step = 0 if name == "start" else args.steps
            z = start(label, row).cuda() if not step else search(generate, label, row, name, step, "cuda")
            score, latent = energy(generate, z, draws(label, row, step, "cuda", report=True))
            scores[name] = score.item()
            decode(vae, latent).save(folder / f"{name}.png")
            print(folder, name, scores[name], flush=True)
        (folder / "je.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
