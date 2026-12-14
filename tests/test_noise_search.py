import math

import pytest

torch = pytest.importorskip("torch", exc_type=ModuleNotFoundError)

from noise_search import draws, search, start


def test_paper_search_chooses_opposite_extremes_from_same_proposals():
    # For z², JE is exactly four times mean(z²) for every sign probe.
    label, row = 207, 31
    eps, _ = draws(label, row, 1, "cpu")
    options = math.sqrt(1 - 0.025**2) * start(label, row) + 0.025 * eps
    norm = options.flatten(1).norm(dim=1)
    for name, index in [("low", norm.argmin()), ("high", norm.argmax())]:
        result = search(torch.square, label, row, name, 1, "cpu")
        torch.testing.assert_close(result[0], options[index])


def test_conditioning_root_and_euler_direction():
    from sample_conditioning import checkpoint, endpoint

    assert checkpoint("random", 1) == checkpoint("wordnet", 1) == "wordnet-depth00"
    assert checkpoint("random", 25) == "permuted-depth04"
    assert checkpoint("ibot", 589) == "ibot-k0589"
    times = []

    def velocity(x, t, labels):
        times.append(t.item())
        return torch.ones_like(x)

    result = endpoint(velocity, torch.zeros(1, 2), torch.tensor([1000]))
    torch.testing.assert_close(result, torch.ones_like(result))
    assert times == pytest.approx([step / 20 for step in range(20)])
