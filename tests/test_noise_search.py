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
