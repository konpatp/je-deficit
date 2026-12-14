"""The ONE Jacobian-energy entry point.

"for the multiple-step diffusion models we
will compute the JE by doing backward VJP (recomputation tricks; per diffusion step; and backprop within the step) +
Rademacher + 8 probe Hutchinson."

``jacobian_energy(fn, z, kind=...)`` returns per-row estimates of the squared Frobenius norm of the Jacobian of a
row-independent map (rows of ``z`` -> rows of the output), ``E ||J^T u||^2 = ||J||_F^2`` with ``u`` Rademacher on the
output, 8 probes by default:

* ``kind="single-pass"`` (one-step generators: iMF, GANs, GAT, Drifting latent maps ...): output-side VJPs via
  ``lipdiff.sensitivity.hutchinson_frobenius_history``.
* ``kind="multi-step"`` (multi-step samplers): output-side VJPs backpropagated through the whole trajectory. Pass ``fn``
  as the SEQUENCE of per-step maps ``[step_0, step_1, ...]`` (``x_{k+1} = step_k(x_k)``): each step runs under activation
  checkpointing, so the forward keeps only the step boundaries and every backward recomputes one step's activations
  (memory of one step plus the boundary states). A single callable is accepted as a one-segment trajectory.
* ``input_sqrt_cov=S`` whitens an input variable by its BASE distribution (``Sigma = S S^T``; e.g. Drifting codes, or a
  style code ``c`` probed with its untruncated covariance): ``tr(J Sigma J^T) = E ||S^T J^T u||^2``, so whitening keeps
  the backward VJP (mode ``output-vjp-whitened``). Never re-whiten by a selected or rescaled spread.
* ``method="jvp"`` is the explicit opt-in for input-side forward JVPs (``lipdiff.jvp_bank.jvp_many``),
  ``E ||J v||^2 = ||J||_F^2`` (``v = S r`` when whitened); caller-supplied ``tangents`` (keyed paired designs) are
  input-side by construction and use it.
* ``cotangents`` supplies output probes with shape ``(probes, *output.shape)``
  for paired comparisons. The caller owns their identity and isotropic second
  moment. Defaults still draw eight independent Rademacher output probes.

The estimate is the raw squared norm (sum over output coordinates); divide by the output dimension for per-dimension JE.
All modes are unbiased for the same quantity; ``tests/test_je.py`` checks them against the exact Jacobian.
Earlier multi-step numbers computed by forward JVP (tx-2/4/8step) stand: same estimand, no rerun.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import torch
from torch._functorch import config as aot_config

Map = Callable[[torch.Tensor], torch.Tensor]
KINDS = ("single-pass", "multi-step")


@dataclass(frozen=True)
class JacobianEnergy:
    energy: torch.Tensor          # (rows,) mean over probes of the squared norms (float64)
    probe_squares: torch.Tensor   # (rows, probes)
    output: torch.Tensor          # fn(z), detached
    mode: str                     # "output-vjp[-checkpointed][-whitened]" | "input-jvp[-whitened]"


def _rademacher(shape, generator, device, dtype) -> torch.Tensor:
    bits = torch.randint(0, 2, shape, generator=generator, device=device, dtype=torch.int8)
    return bits.to(dtype) * 2.0 - 1.0


def _trajectory_vjp(steps: Sequence[Map], z: torch.Tensor, probes: int, generator,
                    sqrt_cov: torch.Tensor | None = None, cotangents: torch.Tensor | None = None) -> JacobianEnergy:
    """Output-side Rademacher VJPs through a per-step-checkpointed trajectory (recompute each step on backward)."""
    from torch.utils.checkpoint import checkpoint
    x = z.detach().requires_grad_(True)
    h = x
    for step in steps:
        h = checkpoint(step, h, use_reentrant=False) if len(steps) > 1 else step(h)
    if cotangents is not None:
        if cotangents.shape != (probes, *h.shape):
            raise ValueError(f"cotangents must be {(probes, *h.shape)}")
        cotangents = cotangents.to(device=h.device, dtype=h.dtype)
    squares = []
    for p in range(probes):
        u = _rademacher(h.shape, generator, h.device, h.dtype) if cotangents is None else cotangents[p]
        (g,) = torch.autograd.grad(h, x, u, retain_graph=p < probes - 1)
        g = g.reshape(len(z), -1)
        if sqrt_cov is not None:
            g = g @ sqrt_cov.to(device=g.device, dtype=g.dtype)  # rows of (S^T J^T u)^T
        squares.append(g.double().square().sum(1))
    squares = torch.stack(squares, 1)
    mode = "output-vjp-checkpointed" if len(steps) > 1 else "output-vjp"
    return JacobianEnergy(squares.mean(1), squares, h.detach(), mode + ("-whitened" if sqrt_cov is not None else ""))


# Repeated VJPs retain a compiled forward graph. AOT buffer donation assumes
# a single backward and must be disabled before the first compiled forward.
@aot_config.patch(donated_buffer=False)
def jacobian_energy(fn: Map | Sequence[Map], z: torch.Tensor, *, kind: Literal["single-pass", "multi-step"],
                    probes: int = 8, generator: torch.Generator | None = None,
                    input_sqrt_cov: torch.Tensor | None = None, tangents: torch.Tensor | None = None, chunk=None,
                    method: Literal["vjp", "jvp"] = "vjp", cotangents: torch.Tensor | None = None) -> JacobianEnergy:
    """Per-row ``||J||_F^2`` (or ``tr(J Sigma J^T)`` with ``input_sqrt_cov``) from ``probes`` Rademacher probes."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if probes < 1:
        raise ValueError("probes must be >= 1")
    if method not in ("vjp", "jvp"):
        raise ValueError("method must be 'vjp' or 'jvp'")
    steps = list(fn) if isinstance(fn, (list, tuple)) else [fn]
    if len(steps) > 1 and kind != "multi-step":
        raise ValueError("a sequence of step maps is a multi-step trajectory")
    if len(steps) > 1:
        fn = lambda x: _compose(steps, x)  # noqa: E731 -- the JVP opt-in needs the composed map
    input_side = method == "jvp" or tangents is not None
    if cotangents is not None:
        if input_side:
            raise ValueError("cotangents are output probes and cannot be combined with input JVP probes")
        return _trajectory_vjp(steps, z, probes, generator, input_sqrt_cov, cotangents)
    if input_sqrt_cov is not None and not input_side:
        flat_dim = z[0].numel()
        if input_sqrt_cov.shape != (flat_dim, flat_dim):
            raise ValueError(f"input_sqrt_cov must be ({flat_dim}, {flat_dim})")
        return _trajectory_vjp(steps, z, probes, generator, input_sqrt_cov)
    if kind == "multi-step" and not input_side:
        return _trajectory_vjp(steps, z, probes, generator)
    if kind == "single-pass" and not input_side:
        from lipdiff.sensitivity import hutchinson_frobenius_history
        result = hutchinson_frobenius_history(fn, z, probes=probes, generator=generator, rademacher=True)
        squares = result.probe_squares.double()
        return JacobianEnergy(squares.mean(1), squares, result.output, "output-vjp")
    from lipdiff.jvp_bank import jvp_many
    if tangents is None:
        flat_dim = z[0].numel()
        r = _rademacher((probes, len(z), flat_dim), generator, z.device, z.dtype)
        if input_sqrt_cov is not None:
            if input_sqrt_cov.shape != (flat_dim, flat_dim):
                raise ValueError(f"input_sqrt_cov must be ({flat_dim}, {flat_dim})")
            r = r @ input_sqrt_cov.to(device=z.device, dtype=z.dtype).T
        tangents = r.reshape(probes, *z.shape)
    output, pushed = jvp_many(fn, z, tangents, chunk=chunk)
    squares = pushed.reshape(pushed.shape[0], pushed.shape[1], -1).double().square().sum(-1).T  # (rows, probes)
    mode = "input-jvp-whitened" if input_sqrt_cov is not None else "input-jvp"
    return JacobianEnergy(squares.mean(1), squares, output.detach(), mode)


@dataclass(frozen=True)
class TappedEnergies:
    z: JacobianEnergy                       # energy of the map z -> output (mode "output-vjp")
    tap: dict                               # name -> (rows, probes) unit-probe squares of the map tap -> output
    tap_whitened: dict                      # name -> (rows, probes) squares of S^T J^T u (only for taps given a sqrt-cov)


@aot_config.patch(donated_buffer=False)
def jacobian_energy_taps(fn: Callable, z: torch.Tensor, *, probes: int = 8, generator: torch.Generator | None = None,
                         tap_sqrt_cov: dict | None = None) -> TappedEnergies:
    """One backward per probe gives the energy of ``z -> output`` AND of ``tap -> output`` for intermediate tensors.

    ``fn(z)`` returns ``(output, {name: tensor})``; each tapped tensor must be computed from ``z`` inside ``fn`` and feed
    the output (e.g. a generator's style code after truncation/guidance). The Rademacher output probe ``u`` is shared:
    ``autograd.grad(output, [z, *taps], u)`` yields ``J_z^T u`` and ``J_tap^T u``, each an unbiased single-pass VJP
    estimate (``lipdiff.je`` standard) of its own ``||J||_F^2``; ``tap_sqrt_cov[name] = S`` also gives
    ``tr(J Sigma J^T) = E||S^T J^T u||^2`` with a BASE covariance ``Sigma = S S^T`` (never a selected spread).
    """
    x = z.detach().requires_grad_(True)
    output, taps = fn(x)
    names = list(taps)
    squares = []
    tap_sq = {n: [] for n in names}
    tap_wh = {n: [] for n in (tap_sqrt_cov or {})}
    for p in range(probes):
        u = _rademacher(output.shape, generator, output.device, output.dtype)
        grads = torch.autograd.grad(output, [x] + [taps[n] for n in names], u, retain_graph=p < probes - 1)
        squares.append(grads[0].reshape(len(z), -1).double().square().sum(1))
        for n, g in zip(names, grads[1:]):
            g = g.reshape(len(z), -1)
            tap_sq[n].append(g.double().square().sum(1))
            if n in tap_wh:
                tap_wh[n].append((g @ tap_sqrt_cov[n].to(device=g.device, dtype=g.dtype)).double().square().sum(1))
    squares = torch.stack(squares, 1)
    return TappedEnergies(JacobianEnergy(squares.mean(1), squares, output.detach(), "output-vjp"),
                          {n: torch.stack(v, 1) for n, v in tap_sq.items()}, {n: torch.stack(v, 1) for n, v in tap_wh.items()})


def _compose(steps: Sequence[Map], x: torch.Tensor) -> torch.Tensor:
    for step in steps:
        x = step(x)
    return x
