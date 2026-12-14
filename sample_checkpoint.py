"""Generate one ImageNet image with a Figure 7 training checkpoint."""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file

from noise_search import decode

STEPS = {
    "gat-s": (10000, 20000, 30000, 40000, 50000),
    "gat-b": (10000, 20000, 30000, 40000, 50000),
    "imf-b": (100000, 200160, 300240, 400320),
}


def load_generator(name, path):
    state = load_file(str(path))
    if name == "imf-b":
        sys.path.insert(0, str(Path("imeanflow").resolve()))
        from imf import iMeanFlow

        model = iMeanFlow("imfDiT_B_2").net
        del model.v_final_layer  # This run trained only the average velocity (u).
        # The training run numbered the shared and output blocks consecutively.
        blocks = ([f"shared_blocks.{i}" for i in range(len(model.shared_blocks))]
                  + [f"u_heads.{i}" for i in range(len(model.u_heads))])
        for key in list(state):
            if key.startswith("physical_blocks."):
                _, index, suffix = key.split(".", 2)
                state[f"{blocks[int(index)]}.{suffix}"] = state.pop(key)
    else:
        sys.path.insert(0, str(Path("GAT").resolve()))
        from models.generator import GAT_models

        model = GAT_models[name.upper() + "/2"](
            input_size=32, num_classes=1000, z_dims=[768], fused_attn=True, qk_norm=True
        )
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def sample(model, name, label, seed, device):
    from diffusers import AutoencoderKL

    y = torch.tensor([label], device=device)
    rng = torch.Generator().manual_seed(seed)
    if name == "imf-b":
        noise = torch.randn((1, 4, 32, 32), generator=rng).to(device)
        t = torch.ones(1, device=device)
        seq = model._build_sequence(noise, t, t, 0.40 * t, 0.65 * t, y.int())
        for block in (*model.shared_blocks, *model.u_heads):
            seq = block(seq, model.rope_freqs)
        velocity = model.unpatchify(model.u_final_layer(seq[:, model.prefix_tokens:]))
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse",
                                          revision="31f26fdeee1355a5c34592e401dd41e45d25a493")
        return decode(vae.to(device), noise - velocity)

    noise = torch.randn((1, 64), generator=rng).to(device)
    latent = model(x=torch.zeros((1, 4, 32, 32), device=device), y=y, z=noise,
                   guidance_scale=1.0, truncation_psi=0.0)
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema",
                                       revision="f04b2c4b98319346dad8c65879f680b1997b204a")
    image = vae.to(device).decode(latent / 0.18215).sample[0]
    return Image.fromarray(((image + 1) * 127.5).clamp(0, 255).round().byte().permute(1, 2, 0).cpu().numpy())


def main():
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=STEPS)
    parser.add_argument("step", type=int)
    parser.add_argument("--label", type=int, default=207)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", type=Path, help="Use a local safetensors file")
    args = parser.parse_args()
    if args.step not in STEPS[args.model]:
        parser.error(f"Choose a step from {STEPS[args.model]}")
    if not 0 <= args.label < 1000:
        parser.error("Choose an ImageNet class from 0 to 999.")
    path = args.weights or hf_hub_download("konpat/je-deficit", f"{args.model}/{args.step}/ema.safetensors",
                                           revision="d462aca926d7723a5627f09fcc8a74341f486e59")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_generator(args.model, path).to(device)
    image = sample(model, args.model, args.label, args.seed, device)
    output = Path("out") / f"{args.model}-{args.step}-{args.label}-{args.seed}.png"
    output.parent.mkdir(exist_ok=True)
    image.save(output)
    print(output)


if __name__ == "__main__":
    main()
