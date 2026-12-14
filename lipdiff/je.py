"""Jacobian energy per output coordinate, estimated without building the Jacobian."""

import torch


@torch.enable_grad()
def je(model, z, probes=8, *, generator=None):
    """Return one JE estimate per input. The model must process samples independently."""
    if probes < 1:
        raise ValueError("Use at least one probe.")

    z = z.detach().requires_grad_(True)
    y = model(z)
    output_dim = y[0].numel()

    # Each random sign vector v gives an unbiased estimate of ||J||² via ||Jᵀv||².
    estimates = []
    for i in range(probes):
        bits = torch.randint(0, 2, y.shape, device=y.device, dtype=torch.int8, generator=generator)
        v = 2 * bits.to(y.dtype) - 1
        (jtv,) = torch.autograd.grad(y, z, grad_outputs=v, retain_graph=i + 1 < probes)
        estimates.append(jtv.reshape(len(z), -1).double().square().sum(dim=1))

    return torch.stack(estimates).mean(dim=0) / output_dim


if __name__ == "__main__":
    # Doubling each coordinate gives J = 2I, so every sample has JE = 4.
    print(je(lambda z: 2 * z, torch.randn(3, 5)))
elif __package__:
    # Earlier releases exposed the unnormalized, per-probe measurements here.
    from .estimators import JacobianEnergy, TappedEnergies, jacobian_energy, jacobian_energy_taps
