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


def test_poppler_is_needed_only_for_pixel_comparisons(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setenv('PATH', '')
    spec = json.loads((ROOT/'figures.json').read_text())['figures']['path-stretch-geometry']
    reference = ROOT/'reference/paper'/spec['paper_asset']
    assert make_figures.compare(reference, spec) == 'same bytes as the paper'
    different = tmp_path/'different.pdf'
    different.write_bytes(reference.read_bytes() + b'\n')
    with pytest.raises(RuntimeError, match='Install Poppler'):
        make_figures.compare(different, spec)


def test_guided_weight_groups_match_saved_plot():
    import numpy as np
    data = ROOT/'data/guided100k'
    with np.load(data/'scores.npz') as scores, np.load(data/'images.npz') as images:
        order = np.argsort(337*np.arange(100000) % 1000, kind='stable')
        weights = scores['weight_sensitivity'][order].reshape(1000, 100)
        distances = np.take_along_axis(images['dreamsim_nn'], weights.argsort(axis=1), axis=1)
    means = distances.reshape(1000, 5, 20).mean(axis=(0, 2), dtype=float)
    buckets = json.loads((data/'options_k5.json').read_text())['buckets']['weight_sensitivity']
    np.testing.assert_allclose(means, [row['nn'][0] for row in buckets], rtol=0, atol=1e-7)
