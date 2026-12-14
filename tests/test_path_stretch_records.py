"""The released path-stretch data is the output of the shipped measurement code.

Checks that the frozen protocol source matches its retained manifest and that the WordNet and
permuted rows (retained WordNet run) and MAE/iBOT-L/DINOv2-L rows (retained learned run) of data/conditioning-path-stretch-on-pixels.json equal the retained run's scores."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT/'measure/path_stretch_on_pixels/frozen'
DEPTH_TO_CUT = {0: 1, 4: 25, 6: 115, 7: 252, 9: 589, 16: 1000}


def test_frozen_source_matches_manifest():
    manifest = json.loads((FROZEN/'source-manifest.json').read_text())
    for name, digest in manifest.items():
        assert hashlib.sha256((FROZEN/'source'/name).read_bytes()).hexdigest() == digest, name


def test_released_rows_equal_retained_scores():
    rows = json.loads((ROOT/'data/conditioning-path-stretch-on-pixels.json').read_text())['rows']
    released = {(r['method'], r['cut']): r['stretch'] for r in rows}
    with (FROZEN/'depth-scores.csv').open() as stream:
        retained = {(r['assignment'], DEPTH_TO_CUT[int(r['depth'])]): float(r['S']) for r in csv.DictReader(stream)}
    learned = json.loads((FROZEN.parent/'retained/learned-summary.json').read_text())
    retained.update(((r['method'], r['cut']), r['stretch']) for r in learned)
    roots = {key: value for key, value in released.items() if key[1] == 1}
    assert len(learned) == 15 and set(released) == set(retained) | set(roots)
    assert all(released[key] == value for key, value in retained.items())
    assert set(roots.values()) == {retained['wordnet', 1]}  # every hierarchy starts at the shared root
