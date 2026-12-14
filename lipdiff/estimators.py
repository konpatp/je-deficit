"""Probe-level measurements for the experiments. Use lipdiff.je.je for normalized JE."""

from dataclasses import dataclass

import torch
from torch._functorch import config as aot_config
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class JacobianEnergy:
    energy: torch.Tensor         # Raw squared Frobenius norm per sample
    probe_squares: torch.Tensor  # One row per sample, one column per probe
    output: torch.Tensor
    mode: str


def _signs(shape, like, generator):
    bits = torch.randint(0, 2, shape, device=like.device, dtype=torch.int8, generator=generator)
    return 2 * bits.to(like.dtype) - 1


def _measurements(output, squares, mode):
    return JacobianEnergy(squares.mean(1), squares, output.detach(), mode)


def _forward_probes(steps, z, probes, generator, covariance_root, tangents, chunk):
    from .jvp_bank import jvp_many

    def sample(x):
        for step in steps:
            x = step(x)
        return x

    if tangents is None:
        tangents = _signs((probes, len(z), z[0].numel()), z, generator)
        if covariance_root is not None:
            tangents = tangents @ covariance_root.to(z).T
        tangents = tangents.reshape(probes, *z.shape)

    output, pushed = jvp_many(sample, z, tangents, chunk=chunk)
    squares = pushed.reshape(len(tangents), len(z), -1).double().square().sum(-1).T
    mode = "input-jvp" if covariance_root is None else "input-jvp-whitened"
    return _measurements(output, squares, mode)


# Compiled graphs must retain their buffers until the final backward pass.
@aot_config.patch(donated_buffer=False)
@torch.enable_grad()
def jacobian_energy(
    fn, z, *, kind, probes=8, generator=None, input_sqrt_cov=None,
    tangents=None, chunk=None, method="vjp", cotangents=None,
):
    """Return raw energies for a callable or a sequence of sampler steps.

    Pass cotangents to reuse output probes across models, or tangents for
    forward-mode measurements. A covariance root S weights inputs by S Sᵀ.
    """
    if kind not in ("single-pass", "multi-step"):
        raise ValueError("kind must be 'single-pass' or 'multi-step'")
    if probes < 1:
        raise ValueError("probes must be >= 1")
    if method not in ("vjp", "jvp"):
        raise ValueError("method must be 'vjp' or 'jvp'")
    steps = fn if isinstance(fn, (list, tuple)) else [fn]
    if not steps or (len(steps) > 1 and kind != "multi-step"):
        raise ValueError("Provide one map or a nonempty multi-step trajectory.")
    dim = z[0].numel()
    if input_sqrt_cov is not None and input_sqrt_cov.shape != (dim, dim):
        raise ValueError(f"input_sqrt_cov must be ({dim}, {dim})")
    if method == "jvp" or tangents is not None:
        if cotangents is not None:
            raise ValueError("cotangents cannot be combined with input probes")
        return _forward_probes(steps, z, probes, generator, input_sqrt_cov, tangents, chunk)

    z = z.detach().requires_grad_(True)
    y = z
    for step in steps:
        y = checkpoint(step, y, use_reentrant=False) if len(steps) > 1 else step(y)
    if cotangents is not None:
        if cotangents.shape != (probes, *y.shape):
            raise ValueError(f"cotangents must be {(probes, *y.shape)}")
        cotangents = cotangents.to(y)

    squares = []
    for i in range(probes):
        v = _signs(y.shape, y, generator) if cotangents is None else cotangents[i]
        (gradient,) = torch.autograd.grad(y, z, v, retain_graph=i + 1 < probes)
        gradient = gradient.reshape(len(z), -1)
        if input_sqrt_cov is not None:
            gradient = gradient @ input_sqrt_cov.to(gradient)
        # Match the original single-pass reduction, including its rounding.
        if kind == "single-pass" and input_sqrt_cov is None and cotangents is None:
            squares.append(gradient.norm(dim=1).square().double())
        else:
            squares.append(gradient.double().square().sum(1))

    mode = "output-vjp-checkpointed" if len(steps) > 1 else "output-vjp"
    if input_sqrt_cov is not None:
        mode += "-whitened"
    return _measurements(y, torch.stack(squares, dim=1), mode)


@dataclass(frozen=True)
class TappedEnergies:
    z: JacobianEnergy
    tap: dict
    tap_whitened: dict


@aot_config.patch(donated_buffer=False)
@torch.enable_grad()
def jacobian_energy_taps(fn, z, *, probes=8, generator=None, tap_sqrt_cov=None):
    """Measure inputs and intermediate tensors using the same output probes.

    The model returns (output, {name: intermediate_tensor}).
    """
    z = z.detach().requires_grad_(True)
    output, taps = fn(z)
    roots = tap_sqrt_cov or {}
    inputs = []
    raw = {name: [] for name in taps}
    weighted = {name: [] for name in roots}
    for i in range(probes):
        v = _signs(output.shape, output, generator)
        dz, *gradients = torch.autograd.grad(output, [z, *taps.values()], v, retain_graph=i + 1 < probes)
        inputs.append(dz.reshape(len(z), -1).double().square().sum(1))
        for name, grad in zip(taps, gradients):
            grad = grad.reshape(len(z), -1)
            raw[name].append(grad.double().square().sum(1))
            if name in roots:
                scaled = grad @ roots[name].to(grad)
                weighted[name].append(scaled.double().square().sum(1))

    return TappedEnergies(
        _measurements(output, torch.stack(inputs, 1), "output-vjp"),
        {k: torch.stack(v, 1) for k, v in raw.items()},
        {k: torch.stack(v, 1) for k, v in weighted.items()},
    )
