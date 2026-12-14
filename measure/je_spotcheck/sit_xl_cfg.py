"""Spot-check the guided SiT-XL/2 JE (Fig. 7, released checkpoint) on a 1% slice, from the official code.

Recomputes the saved per-probe energies ||J^T r||^2 / 4096 of the 20-step Euler map z -> x_1 for a slice of
the 10,000 paired noises, with the protocol's recorded seeds (figure_sources/raw/size-guidance/
sit-xl-cfg-protocol.json): noise 202611160000+id (CPU float32 randn), probe 202611170000+8*id+p (CPU Rademacher),
label id mod 1000, grid linspace(0, 1, 21), the official forward_with_cfg on a doubled batch at every scale,
FP32 with TF32 off and math attention.

    python sit_xl_cfg.py --sit-source DIR --checkpoint SiT-XL-2-256.pt --out spotcheck.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

CHECKPOINT_SHA256 = 'e645b5cd82d1d645cfd9b7c96041b56b2a0aa61faed90c0869e79be02ab55aca'
MODELS_SHA256 = '677cfa2cf5a7db122abd014d6d92d7ac5f39745f571773a6adcc26c7d2f33d89'
DIM, PROBES, STEPS = 4 * 32 * 32, 8, 20


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 24), b''):
            digest.update(block)
    return digest.hexdigest()


def noise(i):
    return torch.randn(4, 32, 32, generator=torch.Generator().manual_seed(202611160000 + i), dtype=torch.float32)


def probe(i, p):
    bits = torch.randint(0, 2, (4, 32, 32), generator=torch.Generator().manual_seed(202611170000 + 8 * i + p),
                         dtype=torch.int8)
    return (2 * bits - 1).float()


def sample(net, z, labels, cfg):
    """Euler from noise (t=0) to data (t=1) with the official forward_with_cfg on a doubled batch."""
    times = torch.linspace(0, 1, STEPS + 1, dtype=torch.float32)
    y = torch.cat([labels, torch.full_like(labels, 1000)])
    x = z
    for k in range(STEPS):
        t = torch.full((2 * len(z),), float(times[k]), device=z.device)
        v = net.forward_with_cfg(torch.cat([x, x]), t, y, cfg)[:len(z)]
        x = x + float(times[k + 1] - times[k]) * v
    return x


def measure(net, ids, cfg):
    """Per-probe energies [probe][sample] for one batch of noise ids."""
    z = torch.stack([noise(i) for i in ids]).cuda().requires_grad_(True)
    labels = torch.tensor([i % 1000 for i in ids], device='cuda')
    x = sample(net, z, labels, cfg)
    energies = []
    for p in range(PROBES):
        r = torch.stack([probe(i, p) for i in ids]).cuda()
        (g,) = torch.autograd.grad(x, z, r, retain_graph=p < PROBES - 1)
        energies.append((g.flatten(1).pow(2).sum(1) / DIM).tolist())
    return energies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sit-source', type=Path, required=True, help='official SiT repository at cbde832a')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cfg', type=float, nargs='+', default=[1.0, 4.0])
    parser.add_argument('--ids', type=int, nargs='+', default=[101 * k for k in range(100)])   # 1%, 100 classes
    parser.add_argument('--batch', type=int, default=4)
    args = parser.parse_args()
    if sha(args.sit_source/'models.py') != MODELS_SHA256 or sha(args.checkpoint) != CHECKPOINT_SHA256:
        sys.exit('official SiT source or checkpoint differs from the protocol')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    sys.path.insert(0, str(args.sit_source))
    from models import SiT_models
    net = SiT_models['SiT-XL/2'](input_size=32, num_classes=1000)
    state = torch.load(args.checkpoint, map_location='cpu')
    net.load_state_dict(state.get('ema', state) if isinstance(state, dict) and 'ema' in state else state)
    net = net.cuda().eval().requires_grad_(False)
    rows, batch = [], args.batch
    for cfg in args.cfg:
        start = 0
        while start < len(args.ids):
            ids = args.ids[start:start + batch]
            try:
                energies = measure(net, ids, cfg)
            except torch.OutOfMemoryError:   # the graph of 20 XL steps: halve the batch (samples are independent)
                if batch == 1:
                    raise
                batch //= 2
                torch.cuda.empty_cache()
                print(f'out of memory: batch {batch}', flush=True)
                continue
            for n, i in enumerate(ids):
                rows.append(dict(id=i, cfg=cfg, probe_energy=[e[n] for e in energies]))
            start += len(ids)
            save(args.out, rows)
            print(f'cfg {cfg}: {start}/{len(args.ids)}', flush=True)
    save(args.out, rows)


def save(out, rows):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.tmp').write_text(json.dumps(dict(schema='sit-xl-cfg-spotcheck/1', rows=rows), indent=1))
    out.with_suffix('.tmp').replace(out)


if __name__ == '__main__':
    main()
