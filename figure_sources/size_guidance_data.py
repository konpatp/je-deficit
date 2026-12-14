"""Verify Figure6 against retained per-noise/output-probe scalars and export CSV.

No GPU, checkpoint, ImageNet files or original machine paths are required.
These inputs rebuild the plotted statistics from stored derivative norms and
DreamSim distances; evaluating a new generator requires the research code.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RAW = HERE/'raw/size-guidance'


def point_intervals(je, dist, labels, draws=2000):
    """Same fixed-class, within-class-noise bootstrap as the retained analysis."""
    order = np.argsort(labels, kind='stable')
    j = je[order].reshape(1000, 10)
    d = dist[order].reshape(1000, 10)
    rng = np.random.default_rng(202611131698)
    medians, means = [], []
    for first in range(0, draws, 20):
        indices = rng.integers(10, size=(min(20, draws-first), 1000, 10))
        classes = np.arange(1000)[None, :, None]
        medians.extend(np.median(j[classes, indices].reshape(len(indices), -1), axis=1))
        means.extend(d[classes, indices].mean(axis=(1, 2)))
    return np.quantile(medians, [.025, .975]).tolist(), np.quantile(means, [.025, .975]).tolist()


def export_csv(path, arrays):
    """One sample-condition row with all eight unnormalized probe norms."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as binary:
        with gzip.GzipFile(filename='', mode='wb', fileobj=binary, mtime=0) as packed:
            with io.TextIOWrapper(packed, encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['K', 'input_id', 'class_id', 'JE_per_dim', 'DreamSim_NN',
                                 'nearest_reference_id', 'NN_gain_vs_K0'] +
                                [f'probe{p}_squared_VJP_norm' for p in range(8)])
                for k in range(5):
                    for row, index in enumerate(arrays['ids']):
                        writer.writerow([k, int(index), int(arrays['labels'][row]),
                            arrays['JE_per_dim'][k, row], arrays['DreamSim_NN'][k, row],
                            int(arrays['nearest_reference_id'][k, row]), arrays['NN_gain_vs_K0'][k, row],
                            *arrays['probe_energy_fp64'][k, row]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=RAW)
    parser.add_argument('--output-data', type=Path,
                        help='Rebuild minimal rendering JSON after checking all measured values')
    parser.add_argument('--csv', type=Path, help='Export the complete 50K-row gzip CSV')
    args = parser.parse_args()
    manifest = json.loads((args.raw/'manifest.json').read_text())
    for name, entry in manifest['files'].items():
        content = (args.raw/name).read_bytes()
        if hashlib.sha256(content).hexdigest() != entry['sha256']:
            raise ValueError(f'Raw measurement checksum changed: {name}')
    with np.load(args.raw/'sit-k0-4-10k-raw.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    if not np.array_equal(arrays['K'], np.arange(5)) or not np.array_equal(arrays['ids'], np.arange(10000)):
        raise ValueError('Expected five full K0–4 conditions on the same10K inputs')
    if not np.array_equal(np.bincount(arrays['labels'], minlength=1000), np.full(1000, 10)):
        raise ValueError('Expected ten noises per ImageNet class')
    probes = arrays['probe_energy_fp64']
    if probes.shape != (5, 10000, 8) or not np.isfinite(probes).all() or (probes < 0).any():
        raise ValueError('Invalid raw output-probe energies')
    je = probes.mean(-1)/4096
    dist = arrays['DreamSim_NN']
    if not np.array_equal(je, arrays['JE_per_dim']) or dist.shape != (5, 10000) or not np.isfinite(dist).all():
        raise ValueError('Invalid per-noise JE or DreamSim')
    if not np.array_equal(dist[0:1]-dist, arrays['NN_gain_vs_K0']):
        raise ValueError('Incorrect paired correction gains')
    retained = json.loads((args.raw/'sit-summary.json').read_text())
    points = []
    for k in range(5):
        ci_je, ci_dist = point_intervals(je[k], dist[k], arrays['labels'])
        actual = dict(JE_median=float(np.median(je[k])), JE_mean=float(je[k].mean()),
                      JE_ci95=ci_je, JE_p95=float(np.quantile(je[k], .95)),
                      JE_p99=float(np.quantile(je[k], .99)), JE_max=float(je[k].max()),
                      DreamSim_NN_mean=float(dist[k].mean()), DreamSim_NN_ci95=ci_dist)
        point = retained['points'][k]
        if point['K'] != k or point['samples'] != 10000 or point['total_nfe'] != 100:
            raise ValueError('Changed generator definition')
        for key, value in actual.items():
            if not np.array_equal(np.asarray(value), np.asarray(point[key])):
                raise ValueError(f'Raw statistics disagree with retained K{k}: {key}')
        points.append(dict(point, **actual))
    correction = {key: retained[key] for key in
                  ['status', 'samples', 'total_nfe', 'definition', 'scientific_sha256', 'reference_sha256']}
    correction.update(K=list(range(5)), points=points)
    payload = dict(baseline=json.loads((args.raw/'baseline-retained-points.json').read_text()),
                   correction=correction)
    if args.output_data:
        args.output_data.parent.mkdir(parents=True, exist_ok=True)
        args.output_data.write_text(json.dumps(payload, indent=2)+'\n')
    if args.csv:
        export_csv(args.csv, arrays)
    print(json.dumps(dict(status='verified', sample_condition_rows=50000, output_probes=400000,
                          point_statistics_and_intervals_match=True)))


if __name__ == '__main__':
    main()
