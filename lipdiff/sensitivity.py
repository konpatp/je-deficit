"""Batched local-sensitivity estimators for a per-sample map F: R^d -> R^m.

Everything here assumes the map is **block diagonal across the batch**: sample i
of the output depends only on sample i of the input. That is true for the iMF
DiT (attention is over tokens within one sample, normalisation is per token),
and `assert_block_diagonal` below turns the assumption into a mechanical check
rather than a comment.

Given that, one JVP or VJP call on a batch of B seeds yields B independent
Jacobian-vector products, so a power iteration over B seeds costs the same
number of network calls as a power iteration over one.

Three estimators, in decreasing fidelity and cost:

* `power_iteration` -> sigma_max(J), the local Lipschitz constant.
* `hutchinson_frobenius` -> ||J||_F, total sensitivity in all directions.
* `directional_finite_difference` -> ||F(z + eps v) - F(z)|| / eps, a
  derivative-free sanity check on the two above.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch

Map = Callable[[torch.Tensor], torch.Tensor]


# --------------------------------------------------------------------------- #
# per-sample vector helpers
# --------------------------------------------------------------------------- #


def flat_norm(x: torch.Tensor) -> torch.Tensor:
    """Per-sample L2 norm: [B, ...] -> [B]."""
    return x.reshape(x.shape[0], -1).norm(dim=1)


def normalize(x: torch.Tensor, eps: float = 1e-30) -> torch.Tensor:
    """Per-sample L2 normalisation, safe at zero."""
    n = flat_norm(x).clamp_min(eps)
    return x / n.reshape(-1, *([1] * (x.dim() - 1)))


def rademacher_like(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    bits = torch.randint(0, 2, x.shape, generator=generator, device=x.device, dtype=torch.int8)
    return bits.to(x.dtype) * 2.0 - 1.0


# --------------------------------------------------------------------------- #
# autodiff primitives
# --------------------------------------------------------------------------- #


def jvp(fn: Map, z: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward-mode Jacobian-vector product. Returns (F(z), J v)."""
    return torch.func.jvp(fn, (z,), (v,))


def jvp_double_backward(fn: Map, z: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reverse-mode-only Jacobian-vector product (the double-backward trick).

    Fallback for maps whose forward-mode rules are incomplete: builds J^T w as a
    function of a dummy cotangent w, then differentiates *that* with respect to
    w to recover J v. Costs two backward passes instead of one forward-mode
    pass, and only needs each op to support double backward.
    """
    # Functional reverse transforms also compose under full-graph compilation;
    # requires_grad_()/autograd.grad inside the traced function do not. Avoid
    # forward AD here: that is precisely the unsupported path this API replaces.
    y, pullback = torch.func.vjp(fn, z.detach())
    _, transpose_pullback = torch.func.vjp(
        lambda w: pullback(w)[0], torch.zeros_like(y))
    (j_v,) = transpose_pullback(v)
    return y.detach(), j_v.detach()


def vjp(fn: Map, z: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reverse-mode vector-Jacobian product. Returns (F(z), J^T u)."""
    z = z.detach().requires_grad_(True)
    y = fn(z)
    (jt_u,) = torch.autograd.grad(y, z, grad_outputs=u)
    return y.detach(), jt_u.detach()


# --------------------------------------------------------------------------- #
# validity checks
# --------------------------------------------------------------------------- #


def assert_block_diagonal(
    fn: Map,
    z: torch.Tensor,
    *,
    use_double_backward: bool = False,
    atol: float = 1e-8,
) -> float:
    """Verify sample i of F(z) depends only on sample i of z.

    Perturbs sample 0 alone and requires every other sample's Jacobian-vector
    product to be exactly zero. Returns the largest leaked magnitude, and raises
    if it exceeds `atol`. Every batched estimate in this module is wrong if this
    fails, so it is a hard gate, not a warning.
    """
    if z.shape[0] < 2:
        raise ValueError("need at least two samples to test batch independence")
    v = torch.zeros_like(z)
    v[0] = torch.randn_like(z[0])
    fwd = jvp_double_backward if use_double_backward else jvp
    _, jv = fwd(fn, z, v)
    leak = flat_norm(jv[1:]).max().item()
    if leak > atol:
        raise AssertionError(
            f"map is not block diagonal across the batch: perturbing sample 0 moved "
            f"other samples by up to {leak:.3e} (> {atol:.1e}). Batched per-sample "
            f"sensitivity estimates would be invalid."
        )
    return leak


# --------------------------------------------------------------------------- #
# estimators
# --------------------------------------------------------------------------- #


@dataclass
class PowerIterationResult:
    """sigma_max estimate plus the evidence that it converged."""

    sigma: torch.Tensor  # [B] final estimate
    history: torch.Tensor  # [B, K] estimate after each iteration
    output: torch.Tensor  # [B, ...] F(z), computed for free
    top_direction: torch.Tensor  # [B, ...] converged right singular vector

    @property
    def relative_change(self) -> torch.Tensor:
        """|sigma_K - sigma_{K-1}| / sigma_K, per sample. Convergence receipt."""
        if self.history.shape[1] < 2:
            return torch.full_like(self.sigma, float("nan"))
        last, prev = self.history[:, -1], self.history[:, -2]
        return (last - prev).abs() / last.clamp_min(1e-30)


def power_iteration(
    fn: Map,
    z: torch.Tensor,
    *,
    iterations: int = 8,
    generator: torch.Generator | None = None,
    use_double_backward: bool = False,
    v0: torch.Tensor | None = None,
) -> PowerIterationResult:
    """Estimate sigma_max(J_F(z)) per sample by alternating JVP and VJP.

    The iteration is the standard one on J^T J: with v the current estimate of
    the top right singular vector, u = J v / ||J v|| and the next v is
    J^T u / ||J^T u||, with ||J^T u|| -> sigma_max. Each estimate is a lower
    bound, and the sequence increases monotonically to sigma_max, so a small
    `relative_change` is meaningful evidence and a large one is a warning.
    """
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    fwd = jvp_double_backward if use_double_backward else jvp

    v = normalize(torch.randn(z.shape, generator=generator, device=z.device, dtype=z.dtype)) if v0 is None else normalize(v0)
    history = []
    output = None
    for _ in range(iterations):
        output, jv = fwd(fn, z, v)
        u = normalize(jv)
        _, jt_u = vjp(fn, z, u)
        sigma = flat_norm(jt_u)
        history.append(sigma)
        v = normalize(jt_u)

    return PowerIterationResult(
        sigma=history[-1],
        history=torch.stack(history, dim=1),
        output=output.detach(),
        top_direction=v.detach(),
    )


@dataclass
class HutchinsonResult:
    """Frobenius estimate plus every valid probe-prefix estimate."""

    frobenius: torch.Tensor
    history: torch.Tensor
    probe_squares: torch.Tensor
    stderr: torch.Tensor
    output: torch.Tensor


def hutchinson_frobenius_history(
    fn: Map,
    z: torch.Tensor,
    *,
    probes: int = 4,
    generator: torch.Generator | None = None,
    rademacher: bool = True,
) -> HutchinsonResult:
    """Estimate ``||J||_F`` and retain every probe-prefix estimate."""
    if probes < 1:
        raise ValueError("probes must be >= 1")
    output = fn(z)
    squares = []
    for _ in range(probes):
        eps = (rademacher_like(output, generator=generator) if rademacher else
               torch.randn(output.shape, generator=generator, device=output.device,
                           dtype=output.dtype))
        _, jt_eps = vjp(fn, z, eps)
        squares.append(flat_norm(jt_eps) ** 2)
    stack = torch.stack(squares, dim=1)
    count = torch.arange(1, probes + 1, device=stack.device, dtype=stack.dtype)
    means = stack.cumsum(dim=1) / count
    final_mean = means[:, -1]
    if probes > 1:
        energy_stderr = stack.std(dim=1, unbiased=True) / (probes**0.5)
    else:
        energy_stderr = torch.full_like(final_mean, float("nan"))
    return HutchinsonResult(
        frobenius=final_mean.clamp_min(0).sqrt(),
        history=means.clamp_min(0).sqrt(),
        probe_squares=stack,
        stderr=energy_stderr / (2 * final_mean.clamp_min(1e-30).sqrt()),
        output=output.detach(),
    )


def hutchinson_frobenius(
    fn: Map,
    z: torch.Tensor,
    *,
    probes: int = 4,
    generator: torch.Generator | None = None,
    rademacher: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate ||J_F(z)||_F per sample from random cotangents.

    E_eps ||J^T eps||^2 = ||J||_F^2 for eps with identity covariance. Uses VJPs
    only, so it works on any differentiable map and costs one backward pass per
    probe. Returns (frobenius_estimate, per_probe_standard_error).
    """
    result = hutchinson_frobenius_history(
        fn, z, probes=probes, generator=generator, rademacher=rademacher,
    )
    return result.frobenius, result.stderr


@torch.no_grad()
def max_directional_finite_difference(
    fn: Map,
    z: torch.Tensor,
    *,
    alpha: float = 1e-3,
    directions: int = 16,
    generator: torch.Generator | None = None,
    central: bool = True,
) -> dict[str, torch.Tensor]:
    """Derivative-free Lipschitz estimate: max over M random unit directions.

        s_v(z) = ||F(z + eps v) - F(z - eps v)|| / (2 eps),      ||v|| = 1
        L(z)   = max_m s_{v_m}(z)

    This touches no autodiff at all, which is the point: it is an independent
    check on the power-iteration estimate rather than a cheaper version of it.
    In this codebase that independence has already earned its keep once — the
    released model's rotary embedding silently detached the autograd graph, and
    a finite-difference comparison is what exposed it.

    The step is **relative**: `eps = alpha * ||z||`, so it scales with the
    latent rather than assuming a coordinate scale. Central differences are used
    by default; they are second-order accurate, so the usable step range is far
    wider than for one-sided differences.

    A random direction almost never finds the top singular direction in 4096
    dimensions, so this systematically *underestimates* sigma_max — by roughly
    sqrt(d) if the spectrum were flat. It is a seed-ranking statistic, not a
    Lipschitz constant, and `max_over_mean` records how much the maximum beat
    the average, which says whether M directions were enough to see anisotropy.
    """
    if directions < 1:
        raise ValueError("directions must be >= 1")
    eps = (alpha * flat_norm(z)).reshape(-1, *([1] * (z.dim() - 1)))
    base = None if central else fn(z)

    values = []
    for _ in range(directions):
        v = normalize(torch.randn(z.shape, generator=generator, device=z.device, dtype=z.dtype))
        if central:
            difference = fn(z + eps * v) - fn(z - eps * v)
            scale = 2 * eps.reshape(-1)
        else:
            difference = fn(z + eps * v) - base
            scale = eps.reshape(-1)
        values.append(flat_norm(difference) / scale)
    stack = torch.stack(values, dim=1)  # [B, directions]
    maximum = stack.max(dim=1).values
    return {
        "max": maximum,
        "mean": stack.mean(dim=1),
        "max_over_mean": maximum / stack.mean(dim=1).clamp_min(1e-30),
        "directions": stack,
    }


@torch.no_grad()
def epsilon_plateau(
    fn: Map,
    z: torch.Tensor,
    *,
    alphas: Sequence[float] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2),
    directions: int = 8,
    generator_seed: int = 0,
    central: bool = True,
) -> dict[float, torch.Tensor]:
    """Sweep the relative step and return the estimate at each one.

    The usable step is the middle of the plateau. Growth or jitter at tiny steps
    means floating-point cancellation dominates; systematic drift at large steps
    means curvature is being measured instead of the local derivative. Choosing
    the step from an observed plateau is the difference between a measurement
    and a guess.

    The same directions are reused at every step size (one generator seed), so
    differences across the sweep are the step's doing and not resampling noise.
    """
    results = {}
    for alpha in alphas:
        generator = torch.Generator(device=z.device).manual_seed(generator_seed)
        results[alpha] = max_directional_finite_difference(
            fn, z, alpha=alpha, directions=directions, generator=generator, central=central
        )["max"]
    return results


@torch.no_grad()
def directional_finite_difference(
    fn: Map,
    z: torch.Tensor,
    *,
    eps: float = 1e-2,
    directions: int = 4,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Derivative-free root-mean-square directional sensitivity.

    sqrt(E_v ||F(z + eps v) - F(z)||^2) / eps over random *unit* directions v.
    For a linear map this equals ||J||_F / sqrt(d) exactly, which is why the
    squares are averaged before the square root: averaging the norms instead
    would return the strictly smaller mean-norm (Jensen) and not match.

    This is a cross check on `hutchinson_frobenius` that touches no autodiff,
    not an estimate of sigma_max — a random direction almost never finds the
    top singular direction in high dimension.
    """
    base = fn(z)
    totals = torch.zeros(z.shape[0], device=z.device, dtype=torch.float64)
    for _ in range(directions):
        v = normalize(torch.randn(z.shape, generator=generator, device=z.device, dtype=z.dtype))
        moved = fn(z + eps * v)
        totals += (flat_norm(moved - base).double() / eps) ** 2
    return (totals / directions).sqrt().to(z.dtype)
