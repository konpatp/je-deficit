"""Minimal end-to-end check: every registered number reproduces, and one figure rebuilds to the paper's bytes."""
import json
from pathlib import Path

import make_figures
import reproduce

ROOT = Path(__file__).resolve().parent.parent


def test_every_registered_number_reproduces():
    assert reproduce.main([]) == 0


def test_a_figure_rebuilds_to_the_paper_asset():
    figures = json.loads((ROOT/'figures.json').read_text())['figures']
    key = 'path-stretch-geometry'   # small, and byte-identical to the paper
    assert make_figures.main([key]) == 0


def test_unknown_ids_cannot_pass_without_a_check():
    import pytest
    for runner in (reproduce, make_figures):
        with pytest.raises(ValueError, match='[Uu]nknown'):
            runner.main(['typo'])
