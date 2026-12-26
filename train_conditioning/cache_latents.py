"""Encode the ImageNet training images once, so that training does not run the VAE (new file).

torchrun --nproc_per_node=N cache_latents.py --data-path /path/to/imagenet/train --latents-dir latents
"""
import argparse
import os

import numpy as np
import torch
import torch.distributed as dist
from diffusers.models import AutoencoderKL
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from train import center_crop_arr


@torch.no_grad()
def main(args):
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = rank % torch.cuda.device_count()
    transform = transforms.Compose([
        transforms.Lambda(lambda image: center_crop_arr(image, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    dataset = ImageFolder(args.data_path, transform=transform)
    rows = np.array_split(np.arange(len(dataset)), world)[rank]  # one file per GPU, in ImageFolder order
    loader = DataLoader(Subset(dataset, rows), batch_size=args.batch_size, num_workers=args.num_workers)
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(device).eval()
    os.makedirs(args.latents_dir, exist_ok=True)
    out = np.lib.format.open_memmap(f"{args.latents_dir}/moments-{rank:03d}.npy", mode="w+", dtype=np.float32,
                                    shape=(len(rows), 2, 8, 32, 32))
    done = 0
    for images, _ in loader:
        for view, pixels in enumerate((images, images.flip(3))):
            out[done:done + len(images), view] = vae.encode(pixels.to(device)).latent_dist.parameters.cpu().numpy()
        done += len(images)
    out.flush()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--latents-dir", default="latents")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    main(parser.parse_args())
