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


def test_readme_selections(tmp_path, monkeypatch):
    """Run each documented single-series command, including both SiT sizes."""
    import csv
    import re
    from scipy.stats import spearmanr
    monkeypatch.setattr(make_figures, 'OUT', tmp_path)
    examples = re.findall(r'^python make_figures.py (\S+ --\S+ \S+)$', (ROOT/'README.md').read_text(), re.M)
    assert len(examples) == 5
    for cmd in examples + ['path-stretch-fid --model sit-xl']:
        key, flag, choice = cmd.split()
        if key == 'noise-selection-families':  # checked against all source rows above
            continue
        assert make_figures.main([key, flag, choice]) == 0
        assert (tmp_path/key/f'{choice}.pdf').read_bytes().startswith(b'%PDF')
        with (tmp_path/key/f'{choice}.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        if key == 'conditioning-endpoint':
            assert [round(float(r['fid50k']), 1) for r in (rows[0], rows[-1])] == [96.3, 66.3]
        elif key == 'noise-heuristics-guided-100k':
            assert len(rows) == 5
            assert round(float(rows[-1]['dreamsim_nn']) - float(rows[0]['dreamsim_nn']), 3) == .017
        elif key == 'size-guidance':
            assert {r['series'] for r in rows} == {'train', 'steps'}
        elif key == 'path-stretch-fid':
            assert len(rows) == 20
            rho = spearmanr([float(r['fid']) for r in rows], [float(r['stretch_prediction']) for r in rows])
            assert round(rho.statistic, 2) == {'sit-b': .81, 'sit-xl': .79}[choice]


def test_figure_index_and_invalid_selections(capsys):
    import pytest
    assert make_figures.main(['--list']) == 0
    commands = capsys.readouterr().out.splitlines()
    registry = json.loads((ROOT/'figures.json').read_text())['figures']
    assert [s.split()[-1] for s in commands if s.startswith('python ')] == list(registry)
    for args in [['size-guidance','--model','unknown'], ['headline','--model','sit-b'],
                 ['path-stretch-fid','size-guidance','--model','sit-b']]:
        with pytest.raises(SystemExit) as exc:
            make_figures.main(args)
        assert exc.value.code == 2
