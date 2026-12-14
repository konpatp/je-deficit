"""Forward-mode Hutchinson Jacobian energy for complete generators.

The project's portfolio rule measures multistep and sequential
samplers with native input-space forward JVPs and single-pass generators with
ordinary output-space VJPs. For a Rademacher input probe ``v``,
``E ||J v||^2 = ||J||_F^2`` exactly as ``E ||J^T u||^2`` does for an output
probe, and forward mode stores nothing across sampling steps: a 50-step ODE,
a 256-position autoregressive flow and a masked autoregressive sampler all
differentiate at the memory of one step.

Every probe is applied with one ``torch.func.jvp`` vectorised over the probe
axis, so the primal sampler runs once per batch however many probes there are.
A generator with a decoder is differentiated once to its latent output; the
pixel-space energy pushes the latent tangents through the decoder, so the
expensive sampler is never repeated for the second output space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch


Map = Callable[[torch.Tensor], torch.Tensor]


def rademacher_tangents(
    shape: tuple[int, ...], ordinals, *, base_seed: int, stream: int, probes: int,
    first_probe: int = 0,
) -> np.ndarray:
    """Return ``(probes, rows, *shape)`` keyed Rademacher input tangents.

    Each (identity, stream, probe) owns an independent generator, so a probe
    prefix, a resumed shard and a different batch packing all receive the same
    values. ``stream`` separates the latent-space and pixel-space probe sets,
    which must be independent for latent-pixel rank agreement to be unbiased.
    """
    ordinals = np.asarray(ordinals, dtype=np.int64)
    result = np.empty((probes, len(ordinals), *shape), dtype=np.float32)
    for index in range(probes):
        probe = first_probe + index
        for row, ordinal in enumerate(ordinals):
            rng = np.random.default_rng([int(base_seed), int(ordinal), int(stream), int(probe)])
            result[index, row] = rng.integers(0, 2, size=shape, dtype=np.int8) * 2 - 1
    return result


class AdaptiveChunk:
    """How many probe tangents or rows fit; halves on Torch/JAX GPU OOM and remembers.

    Chunking never changes which probes are applied, only how many are pushed
    at once, so the estimate is identical on a 40 GB and an 80 GB A100.
    """

    def __init__(self, size: int | None = None):
        self.size = size

    def run(self, call, total: int):
        while True:
            try:
                return call(self.size)
            except Exception as exc:
                # Both are size limits: memory, or a kernel's 32-bit indexing.
                message = str(exc)
                jax_oom = ("RESOURCE_EXHAUSTED" in message and
                           ("out of memory" in message.lower() or "allocate" in message.lower()))
                if not (isinstance(exc, torch.OutOfMemoryError) or "canUse32BitIndexMath" in message or jax_oom):
                    raise
                if (self.size or total) <= 1:
                    raise
                torch.cuda.empty_cache()
                self.size = max(1, (self.size or total) // 2)


def jvp_many(fn: Map, primal: torch.Tensor, tangents: torch.Tensor, *, chunk=None):
    """Return ``fn(primal)`` and ``J tangents[p]`` for every probe ``p``.

    ``tangents`` has a leading probe axis. The primal is shared by all probes;
    ``chunk`` bounds how many probe tangents are live at once (an int, or an
    ``AdaptiveChunk`` that shrinks on out-of-memory).
    """
    if isinstance(chunk, AdaptiveChunk):
        return chunk.run(lambda size: jvp_many(fn, primal, tangents, chunk=size), len(tangents))
    if tangents.shape[1:] != primal.shape:
        raise ValueError(f"tangents {tuple(tangents.shape)} do not match primal {tuple(primal.shape)}")
    tangents = tangents.to(device=primal.device, dtype=primal.dtype)

    def single(tangent):
        return torch.func.jvp(fn, (primal,), (tangent,))

    batched = torch.func.vmap(single, out_dims=(None, 0))
    size = len(tangents) if chunk is None else max(1, int(chunk))
    output, pieces = None, []
    for start in range(0, len(tangents), size):
        # Each chunk reruns the primal once; outputs agree bit for bit because
        # the primal path never sees the batched tangent.
        value, pushed = batched(tangents[start:start + size])
        output = value if output is None else output
        pieces.append(pushed)
    return output, torch.cat(pieces)


def jvp_many_replicated(fn: Map, primal: torch.Tensor, tangents: torch.Tensor):
    """Reference implementation: one dual-number pass per probe.

    Slower (the primal is recomputed per probe) but needs no batching rules,
    so it is the exactness reference for ``jvp_many`` on any new adapter.
    """
    import torch.autograd.forward_ad as fwAD

    pushed = []
    output = None
    for tangent in tangents.to(device=primal.device, dtype=primal.dtype):
        with fwAD.dual_level():
            dual = fwAD.make_dual(primal, tangent)
            value = fn(dual)
            unpacked = fwAD.unpack_dual(value)
            output = unpacked.primal.detach()
            pushed.append(unpacked.tangent.detach())
    return output, torch.stack(pushed)


def squared_norms(pushed: torch.Tensor) -> torch.Tensor:
    """Per-probe squared norms, ``(probes, rows)`` in float64."""
    return pushed.reshape(pushed.shape[0], pushed.shape[1], -1).double().square().sum(-1)


@dataclass(frozen=True)
class TwoSpaceMeasurement:
    latent: torch.Tensor            # generator output, (rows, *latent)
    pixels: torch.Tensor | None     # decoded output, (rows, *pixels)
    latent_tangents: torch.Tensor   # J_G v for every probe of both sets, (2K or K, rows, *latent)
    latent_squares: torch.Tensor    # ||J_G v||^2 for the latent probe set, (K, rows)
    pixel_squares: torch.Tensor | None  # ||J_D J_G u||^2 for the pixel probe set, (K, rows)


def measure_two_spaces(
    sample: Map, decode: Map | None, z: torch.Tensor, latent_probes: torch.Tensor,
    pixel_probes: torch.Tensor | None, *, chunk: int | None = None,
) -> TwoSpaceMeasurement:
    """Latent and pixel Hutchinson squares on independent probe sets.

    One vectorised JVP pushes both probe sets through the sampler; the pixel
    set's latent tangents are then pushed through the decoder alone.
    """
    if (decode is None) != (pixel_probes is None):
        raise ValueError("a pixel probe set requires a decoder and vice versa")
    probes = latent_probes if pixel_probes is None else torch.cat([latent_probes, pixel_probes])
    sample_chunk, decode_chunk = chunk if isinstance(chunk, tuple) else (chunk, chunk)
    latent, tangents = jvp_many(sample, z, probes, chunk=sample_chunk)
    k = len(latent_probes)
    latent_squares = squared_norms(tangents[:k])
    if decode is None:
        return TwoSpaceMeasurement(latent, None, tangents, latent_squares, None)
    pixels, pixel_tangents = jvp_many(decode, latent, tangents[k:], chunk=decode_chunk)
    return TwoSpaceMeasurement(latent, pixels, tangents, latent_squares, squared_norms(pixel_tangents))


@torch.no_grad()
def finite_difference_agreement(
    fn: Map, z: torch.Tensor, tangent: torch.Tensor, pushed: torch.Tensor,
    *, alphas=(1e-4, 3e-4, 1e-3, 3e-3, 1e-2),
) -> dict:
    """Compare one exact JVP with central differences over a step sweep.

    The step is relative to the input norm. The reported error is the
    cancellation-safe vector form ``||Jv - FD|| / ||Jv||`` per row; the best
    step (the plateau) is the honest comparison, every step is retained.
    """
    scale = z.reshape(len(z), -1).norm(dim=1) / tangent.reshape(len(z), -1).norm(dim=1)
    reference = pushed.reshape(len(z), -1).double()
    rows = []
    for alpha in alphas:
        step = (alpha * scale).reshape(-1, *([1] * (z.dim() - 1))).to(z.dtype)
        difference = (fn(z + step * tangent) - fn(z - step * tangent)).reshape(len(z), -1).double()
        estimate = difference / (2 * step.reshape(-1, 1).double())
        error = (estimate - reference).norm(dim=1) / reference.norm(dim=1).clamp_min(1e-300)
        rows.append(error.cpu().numpy())
    errors = np.stack(rows)  # (alphas, rows)
    best = errors.min(0)
    return {
        "alphas": list(map(float, alphas)),
        "relative_error": errors.tolist(),
        "best_relative_error": best.tolist(),
        "median_best_relative_error": float(np.median(best)),
        "max_best_relative_error": float(best.max()),
    }
