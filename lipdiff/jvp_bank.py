"""Forward-mode probes in optional batches."""

import torch
from typing import Callable

Map = Callable[[torch.Tensor], torch.Tensor]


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
