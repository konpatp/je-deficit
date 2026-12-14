"""Minimal end-to-end check: every registered number reproduces, and one figure rebuilds to the paper's bytes."""
import json
from pathlib import Path

import make_figures
import reproduce

ROOT = Path(__file__).resolve().parent.parent


def test_every_registered_number_reproduces():
    assert reproduce.main([]) == 0


def test_a_figure_rebuilds_to_the_paper_asset():
    key = 'path-stretch-geometry'   # small, and byte-identical to the paper
    assert make_figures.main([key]) == 0


def test_unknown_ids_cannot_pass_without_a_check():
    import pytest
    for runner in (reproduce, make_figures):
        with pytest.raises(ValueError, match='[Uu]nknown'):
            runner.main(['typo'])


def test_pixel_comparison_distinguishes_unrelated_drawings():
    figures = json.loads((ROOT/'figures.json').read_text())['figures']
    def render(key):
        return make_figures.render(ROOT/'reference/paper'/figures[key]['paper_asset'])
    assert render('decoder-generator-geometry') != render('path-stretch-geometry')


def test_one_model_exports_only_its_own_deciles(tmp_path, monkeypatch):
    import csv
    monkeypatch.setattr(make_figures, 'OUT', tmp_path)
    key = 'noise-selection-families'
    assert make_figures.main([key, '--model', 'imf-xl']) == 0
    assert {p.name for p in (tmp_path/key).iterdir()} == {'imf-xl.pdf', 'imf-xl.csv'}
    with (ROOT/'data/noise-selection/deciles.csv').open() as source:
        expected = [r for r in csv.DictReader(source) if r['model'] == 'iMF-XL/2']
    with (tmp_path/key/'imf-xl.csv').open() as table:
        actual = list(csv.DictReader(table))
    assert len(actual) == len(expected) == 10
    for row, original in zip(actual, expected):
        for field in ('decile', 'dreamsim_nn', 'precision', 'fid10k'):
            assert float(row[field]) == float(original[field])
