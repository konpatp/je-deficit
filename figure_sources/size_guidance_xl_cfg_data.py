"""Rebuild the released SiT-XL/2 CFG trail from all50K per-noise scalar records.

CPU only; no checkpoint, ImageNet cache, reference bank or original machine path
is required. Probe energies in this file are ALREADY divided by4096.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / 'raw/size-guidance'
RAW_NAME = 'sit-xl-cfg-10k-raw.npz'
RAW_SHA256 = 'e12c28c9cc71272d3b510f1fc7e9eb80eef87fce554fd19debd7d65367b58c01'
CHECKPOINT_SHA256 = 'e645b5cd82d1d645cfd9b7c96041b56b2a0aa61faed90c0869e79be02ab55aca'
SCALES = (1., 1.5, 2., 3., 4.)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def rebuild(raw):
    if sha(raw) != RAW_SHA256:
        raise ValueError('Original50K per-noise/per-probe raw archive changed')
    with np.load(raw, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}
    if data['probe_energy'].shape != (50000, 8) or len(data['ids']) != 50000:
        raise ValueError('Expected50K observations and400K individual probe energies')
    for key in ('cfg','JE_per_dim','probe_energy','DreamSim_NN'):
        if not np.isfinite(data[key]).all():
            raise ValueError('No nonfinite observation may be dropped')
    if (data['probe_energy'] < 0).any():
        raise ValueError('Squared VJP energies must be nonnegative')
    np.testing.assert_array_equal(data['JE_per_dim'], data['probe_energy'].mean(1))
    source = json.loads((RAW/'sit-xl-cfg-summary.json').read_text())
    if source['checkpoint']['sha256'] != CHECKPOINT_SHA256:
        raise ValueError('Public checkpoint provenance changed')
    rows = []
    for cfg in SCALES:
        selected = data['cfg'] == cfg
        np.testing.assert_array_equal(data['ids'][selected], np.arange(10000))
        np.testing.assert_array_equal(data['labels'][selected], np.arange(10000) % 1000)
        energy = data['JE_per_dim'][selected]
        distance = data['DreamSim_NN'][selected]
        if ((data['nearest_reference_id'][selected] < 0) |
                (data['nearest_reference_id'][selected] >= 1281167)).any():
            raise ValueError('Invalid nearest ImageNet training reference id')
        row = dict(cfg=cfg, samples=10000, JE_median=float(np.median(energy)),
            JE_mean=float(energy.mean()), JE_q10=float(np.quantile(energy,.1)),
            JE_q90=float(np.quantile(energy,.9)),
            DreamSim_NN_mean=float(distance.mean(dtype=np.float64)),
            DreamSim_NN_median=float(np.median(distance)))
        expected = next(item for item in source['rows'] if item['cfg'] == cfg)
        for key in row:
            if not np.isclose(row[key], expected[key], rtol=1e-12, atol=1e-12):
                raise ValueError(f'Rebuilt statistic differs: CFG{cfg} {key}')
        rows.append(row)
    return data, dict(
        model='SiT-XL/2', checkpoint='official public original SiT-XL-2-256x256.pt',
        checkpoint_sha256=CHECKPOINT_SHA256, params_M=675129632/1e6,
        source_repository='https://github.com/willisma/SiT',
        source_commit='cbde832a40b153ccc79603412409da9c9b0c568c',
        steps=20, euler_grid_points=21, latent_dimensions=4096, probes=8,
        precision='FP32; TF32/autocast off; native batch16; output VJP8',
        guidance='official first3-channel CFG; fourth latent channel conditional',
        paired_cohort='10K class-balanced noises paired within these five CFG scales; different cohort/checkpoint from Jorge2M/seed3279 and the correction-trained pair',
        raw_file='figure_sources/raw/size-guidance/'+RAW_NAME, raw_sha256=RAW_SHA256,
        probe_energy_units='Each retained probe energy is ||J^T r||^2/4096, already normalized; JE_per_dim is its eight-probe mean',
        quality='DreamSim0.2.1 ensemble; mean exact nearest-neighbor 1-cosine distance over all1,281,167 ImageNet training images',
        rows=rows)


def export_csv(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fixed gzip mtime and empty embedded filename make the CSV reproducible.
    import io
    with path.open('wb') as stream, gzip.GzipFile(fileobj=stream,mode='wb',filename='',mtime=0) as compressed:
        text = io.TextIOWrapper(compressed, encoding='utf-8', newline='')
        writer = csv.writer(text, lineterminator='\n')
        writer.writerow(['cfg','id','class_id','JE_per_dim','DreamSim_NN','nearest_reference_id']+
            [f'probe_energy_per_dim_{i}' for i in range(8)])
        for i in range(len(data['ids'])):
            writer.writerow([float(data['cfg'][i]), int(data['ids'][i]), int(data['labels'][i]),
                float(data['JE_per_dim'][i]), float(data['DreamSim_NN'][i]),
                int(data['nearest_reference_id'][i]), *map(float,data['probe_energy'][i])])
        text.flush()
        text.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=RAW/RAW_NAME)
    parser.add_argument('--output-data',type=Path,default=HERE/'data/sit-xl-cfg.json')
    parser.add_argument('--csv',type=Path)
    args = parser.parse_args()
    data, points = rebuild(args.raw)
    write(args.output_data, points)
    if args.csv:
        export_csv(args.csv, data)
    print(json.dumps(dict(status='verified',observations=50000,individual_probe_energies=400000,
        raw_sha256=RAW_SHA256,output=str(args.output_data),rows=points['rows'])))


if __name__ == '__main__':
    main()
