"""The JE entry point: every mode estimates ||J||_F^2 (and tr(J Sigma J^T) when whitened) against an exact Jacobian."""
import pytest

torch = pytest.importorskip("torch", reason="Install PyTorch to run the JE estimator tests", exc_type=ModuleNotFoundError)

from lipdiff.je import je, jacobian_energy


def test_paper_energy_uses_output_dimension_and_keeps_samples_separate():
    # Three inputs, two outputs. Only the first two diagonal entries contribute.
    z = torch.tensor([[1., 2., 0.], [3., 4., 0.]])
    with torch.no_grad():
        energy = je(lambda x: x[:, :2].square(), z)
    torch.testing.assert_close(energy, torch.tensor([10., 50.], dtype=torch.float64))


def test_explicit_output_probes_preserve_pairing_and_backward_energy():
    a = torch.tensor([[1., 2.], [3., -1.]], dtype=torch.float64)
    z = torch.ones(3, 2, dtype=a.dtype)
    u = torch.tensor([[1., 1.], [1., -1.]], dtype=a.dtype)[:, None].expand(-1, 3, -1)
    for kind, fn in [("single-pass", lambda x: x @ a.T),
                     ("multi-step", [lambda x: x @ a.T, lambda x: x * 2])]:
        result = jacobian_energy(fn, z, kind=kind, probes=2, cotangents=u)
        expected = (u @ a * (2 if kind == "multi-step" else 1)).square().sum(-1).T
        torch.testing.assert_close(result.probe_squares, expected)
        torch.testing.assert_close(result.energy, torch.full((3,), a.square().sum() * (4 if kind == "multi-step" else 1), dtype=a.dtype))
    with pytest.raises(ValueError, match="cotangents must"):
        jacobian_energy(lambda x: x, z, kind="single-pass", cotangents=u)
    with pytest.raises(ValueError, match="cannot be combined"):
        jacobian_energy(lambda x: x, z, kind="single-pass", probes=2, cotangents=u, method="jvp")


def _linear_map():
    torch.manual_seed(0)
    A = torch.randn(5, 3, dtype=torch.float64)  # output 5, input 3; J = A for every row
    return A, (lambda z: torch.tanh(torch.zeros(1, dtype=z.dtype)) + z @ A.T)


def test_single_pass_and_multi_step_agree_in_expectation():
    A, fn = _linear_map()
    z = torch.randn(4, 3, dtype=torch.float64)
    gen = torch.Generator().manual_seed(1)
    vjp = jacobian_energy(fn, z, kind="single-pass", probes=2000, generator=gen)
    jvp = jacobian_energy(fn, z, kind="multi-step", probes=2000, generator=torch.Generator().manual_seed(2))
    truth = float((A ** 2).sum())
    assert vjp.mode == "output-vjp" and jvp.mode == "output-vjp"  # multi-step defaults to VJP
    assert torch.allclose(vjp.energy, torch.full((4,), truth, dtype=torch.float64), rtol=0.1)
    assert torch.allclose(jvp.energy, torch.full((4,), truth, dtype=torch.float64), rtol=0.1)


def test_input_whitening_gives_trace_j_sigma_jt_by_vjp_and_jvp():
    A, fn = _linear_map()
    z = torch.randn(2, 3, dtype=torch.float64)
    S = torch.diag(torch.tensor([2.0, 0.5, 1.0], dtype=torch.float64))
    truth = torch.full((2,), float(torch.trace(A @ S @ S.T @ A.T)), dtype=torch.float64)
    vjp = jacobian_energy(fn, z, kind="single-pass", probes=2000, generator=torch.Generator().manual_seed(3),
                          input_sqrt_cov=S)
    jvp = jacobian_energy(fn, z, kind="single-pass", probes=2000, generator=torch.Generator().manual_seed(3),
                          input_sqrt_cov=S, method="jvp")
    assert vjp.mode == "output-vjp-whitened" and jvp.mode == "input-jvp-whitened"  # whitening keeps backward VJP
    assert torch.allclose(vjp.energy, truth, rtol=0.1) and torch.allclose(jvp.energy, truth, rtol=0.1)


def _toy_sampler():
    torch.manual_seed(4)
    weights = [torch.randn(3, 3, dtype=torch.float64) * 0.8 for _ in range(3)]
    return [(lambda x, W=W: x + 0.5 * torch.tanh(x @ W.T)) for W in weights]  # three nonlinear "diffusion steps"


def _exact_energy(steps, z):
    def composed(row):
        for step in steps:
            row = step(row[None])[0]
        return row
    return torch.stack([torch.autograd.functional.jacobian(composed, row).square().sum() for row in z])


def test_multi_step_vjp_is_checkpointed_per_step_and_matches_exact_and_jvp_opt_in():
    steps = _toy_sampler()
    z = torch.randn(3, 3, dtype=torch.float64)
    truth = _exact_energy(steps, z)
    vjp = jacobian_energy(steps, z, kind="multi-step", probes=2000, generator=torch.Generator().manual_seed(5))
    jvp = jacobian_energy(steps, z, kind="multi-step", probes=2000, generator=torch.Generator().manual_seed(6),
                          method="jvp")
    assert vjp.mode == "output-vjp-checkpointed" and jvp.mode == "input-jvp"
    assert torch.allclose(vjp.energy, truth, rtol=0.1) and torch.allclose(jvp.energy, truth, rtol=0.1)
    # Recomputation must not change the estimate: same probes, checkpointed vs one uncheckpointed segment.
    plain = jacobian_energy(lambda x: _run(steps, x), z, kind="multi-step", probes=8,
                            generator=torch.Generator().manual_seed(7))
    ckpt = jacobian_energy(steps, z, kind="multi-step", probes=8, generator=torch.Generator().manual_seed(7))
    assert plain.mode == "output-vjp" and torch.allclose(plain.probe_squares, ckpt.probe_squares, rtol=0, atol=1e-12)


def _run(steps, x):
    for step in steps:
        x = step(x)
    return x


def test_tapped_energies_estimate_the_z_and_the_tap_jacobian_energies():
    """One backward through z -> c -> out estimates ||dout/dz||_F^2, ||dout/dc||_F^2 and tr(J S S^T J^T) together."""
    from lipdiff.je import jacobian_energy_taps
    torch.manual_seed(0)
    A, B = torch.randn(5, 3), torch.randn(4, 5)
    embed = lambda z: torch.tanh(z @ A.T)           # z (3) -> c (5)
    render = lambda c: torch.sin(c @ B.T)           # c (5) -> out (4)
    z = torch.randn(3, 3)
    S = torch.linalg.cholesky(torch.eye(5) + 0.3 * torch.ones(5, 5))
    tapped = jacobian_energy_taps(lambda x: _fn(x, embed, render), z,
                                  probes=20000, generator=torch.Generator().manual_seed(7), tap_sqrt_cov={"c": S})
    for i in range(len(z)):
        Jz = torch.autograd.functional.jacobian(lambda x: render(embed(x)), z[i])
        c = embed(z[i])
        Jc = torch.autograd.functional.jacobian(render, c)
        for estimate, exact in ((tapped.z.energy[i], Jz.square().sum()), (tapped.tap["c"][i].mean(), Jc.square().sum()),
                                (tapped.tap_whitened["c"][i].mean(), (Jc @ S).square().sum())):
            assert abs(float(estimate) / float(exact) - 1) < 0.05


def _fn(x, embed, render):
    c = embed(x)
    return render(c), {"c": c}


def test_compiled_checkpointed_map_supports_repeated_vjps():
    # AOT's donated buffers previously failed on the first retain_graph=True.
    # aot_eager exercises the actual compiled-autograd boundary without an
    # unrelated native-code compilation cost in every-time tests.
    from torch._functorch import config as aot_config
    atoms = torch.tensor([[-1., .4], [.6, -.7], [1.2, .8]], dtype=torch.float64)
    step = lambda x: x + .1 * ((x @ atoms.T).softmax(-1) @ atoms - x)
    compiled = torch.compile(step, backend="aot_eager", fullgraph=True)
    z = torch.tensor([[.2, -.7], [.4, .3]], dtype=torch.float64)
    probes = torch.tensor([[[1., 1.], [1., 1.]], [[1., -1.], [1., -1.]]], dtype=z.dtype)
    # Match a real consumer that warmed a compiled backward for parity first.
    # This softmax mixture saves an intermediate eligible for buffer donation.
    with aot_config.patch(donated_buffer=True):
        warm = z.clone().requires_grad_()
        torch.autograd.grad(compiled(warm).sum(), warm)
    before = aot_config.donated_buffer
    expected = jacobian_energy([step, step], z, kind="multi-step", probes=2, cotangents=probes)
    actual = jacobian_energy([compiled, compiled], z, kind="multi-step", probes=2, cotangents=probes)
    torch.testing.assert_close(actual.probe_squares, expected.probe_squares)
    assert aot_config.donated_buffer == before
